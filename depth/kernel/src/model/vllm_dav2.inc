/* Native fixed-graph Depth Anything V2 Small. The K1 path shares the
 * existing vision W8A8 pack, gather, IME dot and FP32 epilogue. */
#include "vllm_dav2.h"
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

struct DV {
    unsigned char *buf;
    const VQFTensor *dir;
    int w,h,nt,q8,ime,f32,attn_ime;
    double encode_ms,attn_ms,decode_ms;
};
static double dv_now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return 1000.*ts.tv_sec + ts.tv_nsec*1.e-6;
}
static const VQFTensor *dv_find(const DV *m,const char *key) {
    for(int i=0;i<m->nt;i++) if(!strcmp(m->dir[i].name,key)) return m->dir+i;
    return NULL;
}
static const float *dv_f32(DV *m,const char *key,size_t count) {
    const VQFTensor *t=dv_find(m,key);
    if(!t || t->qtype!=VQF_QT_F32 || t->layout!=0 || t->bytes!=count*4) return NULL;
    return (const float *)(m->buf+t->offset);
}
void st_dav2_free(DV *m) { if(m){ free(m->buf);free(m); } }
DV *st_dav2_load(const char *path) {
    FILE *f=path?fopen(path,"rb"):NULL;
    if(!f) return NULL;
    DV *m=calloc(1,sizeof *m);
    if(!m || fseek(f,0,SEEK_END)) goto bad;
    long size=ftell(f);
    if(size<456 || size>(160L<<20) || fseek(f,0,SEEK_SET)) goto bad;
    if(posix_memalign((void **)&m->buf,64,(size_t)size)) goto bad;
    if(fread(m->buf,1,size,f)!=(size_t)size) goto bad;
    const VQFHeader *h=(const VQFHeader *)m->buf;
    VQFArchDet a; memcpy(&a,&h->arch,sizeof a);
    if(h->magic!=VQF_MAGIC || h->version!=VQF_VERSION_DET || h->flags!=VQF_FLAG_DET ||
       a.family!=VQF_DET_FAM_DAV2 || a.task!=VQF_DET_TASK_DEPTH || a.n_ops!=81 ||
       a.input_w<112 || a.input_h<84 || a.input_w>784 || a.input_h>588 ||
       a.input_w%14 || a.input_h%14 || !h->n_tensors || h->n_tensors>512 ||
       h->file_len!=(uint64_t)size-8 || h->data_offset>h->file_len ||
       h->data_offset<sizeof(*h)+sizeof(VQFTensor)*h->n_tensors) goto bad;
    m->dir=(const VQFTensor *)(m->buf+sizeof(*h));
    m->nt=h->n_tensors;m->w=a.input_w;m->h=a.input_h;
    uint64_t tag,hash=0xcbf29ce484222325ULL;
    memcpy(&tag,m->buf+h->file_len,8);
    hash=yfnv(&hash,(const uint8_t *)m->dir,sizeof(VQFTensor)*m->nt);
    if(yfnv(&hash,m->buf+h->data_offset,h->file_len-h->data_offset)!=tag) goto bad;
    uint64_t offset=h->data_offset;
    for(int i=0;i<m->nt;i++){
        const VQFTensor *t=m->dir+i;
        if(!t->name[0] || !memchr(t->name,0,sizeof t->name) || t->offset%64 ||
           t->offset<offset || t->offset>h->file_len || t->bytes>h->file_len-t->offset ||
           !t->rows || !t->cols || t->rows>1000000 || t->cols>1000000) goto bad;
        size_t count=(size_t)t->rows*t->cols;
        if(t->qtype==VQF_QT_F32){ if(t->layout || t->bytes!=4*count) goto bad; }
        else if(t->qtype!=VQF_QT_Q8_0 || t->layout!=VQF_LAYOUT_CONV_IME_K1 ||
                t->rows%8 || t->cols%32 || count!=t->bytes) goto bad;
        for(int j=0;j<i;j++) if(!strcmp(t->name,m->dir[j].name)) goto bad;
        offset=t->offset+t->bytes;
    }
    if(!dv_f32(m,"pos",((size_t)(m->w/14)*(m->h/14)+1)*384)) goto bad;
    fclose(f);
    return m;
bad:
    fclose(f); st_dav2_free(m);return NULL;
}
int st_dav2_size(const DV *m,int *w,int *h){
    if(!m||!w||!h)return -1;
    *w=m->w;*h=m->h;return 0;
}
int st_dav2_stats(const DV *m,double *stats,size_t n){
    if(!m||!stats||n<6) return -1;
    stats[0]=m->q8;stats[1]=m->ime;stats[2]=m->f32;
    stats[3]=m->encode_ms;stats[4]=m->attn_ms;stats[5]=m->decode_ms;
    if(n>=7)stats[6]=m->attn_ime;
    return 0;
}

/* Reference W8A8 uses the same signed weights and per-row scaling. Temporary
 * im2col buffers are bounded, including for the last full-resolution layers. */
static int dv_ref(const float *x,float *y,int H,int W,int C,int N,int k,int s,int pad,
                  const void *weights,const float *sc,const float *bias) {
    int OH=(H+2*pad-k)/s+1,OW=(W+2*pad-k)/s+1;
    int P=OH*OW,K=C*k*k,kp=(K+31)&~31,B=256;
    float *a=malloc((size_t)B*K*4),rs[256],*tmp=NULL;
    if(!a) return -1;
    const float *w=weights;
    if(sc) {
        tmp=malloc((size_t)N*K*4);
        if(!tmp){free(a);return -1;}
        const int8_t *q=weights;
        for(int n=0;n<N;n++)for(int j=0;j<K;j++)
            tmp[(size_t)n*K+j]=q[((size_t)(n/8)*(kp/8)+j/8)*64+(n%8)*8+j%8];
        w=tmp;
    }
    for(int p=0;p<P;p+=B){
        int count=P-p<B?P-p:B;
        for(int r=0;r<count;r++){
            int iy=(p+r)/OW*s-pad,ix=(p+r)%OW*s-pad;
            float *row=a+(size_t)r*K;
            for(int u=0;u<k;u++)for(int v=0;v<k;v++){
                float *z=row+(u*k+v)*C;
                if((unsigned)(iy+u)<(unsigned)H && (unsigned)(ix+v)<(unsigned)W)
                    memcpy(z,x+((size_t)(iy+u)*W+ix+v)*C,C*4);
                else memset(z,0,C*4);
            }
            if(sc){
                float mx=0;
                for(int j=0;j<K;j++) if(fabsf(row[j])>mx) mx=fabsf(row[j]);
                rs[r]=mx>0 ? mx/127.f : 1.f;
                float inv=1.f/rs[r];
                for(int j=0;j<K;j++) row[j]=nearbyintf(row[j]*inv);
            }
        }
        float *out=y+(size_t)p*N;
#ifdef __APPLE__
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,N,K,1,a,K,w,K,0,out,N);
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if ((size_t)count*N*K>200000)
#endif
        for(int r=0;r<count;r++)for(int n=0;n<N;n++){
            float sum=0;
            for(int j=0;j<K;j++)sum+=a[r*K+j]*w[n*K+j];
            out[r*N+n]=sum;
        }
#endif
        for(int r=0;r<count;r++)for(int n=0;n<N;n++)
            out[r*N+n]=out[r*N+n]*(sc?rs[r]*sc[n]:1.f)+bias[n];
    }
    free(tmp);free(a);return 0;
}
static int dv_conv(DV *m,const char *key,const float *x,float *y,
                   int H,int W,int C,int N,int k,int s,int pad) {
    if(!strncmp(key,"scratch.refinenet",17))key+=17;
    char name[48];
    if(strlen(key)>29) return -1;
    snprintf(name,sizeof name,"%s.w",key);
    const VQFTensor *t=dv_find(m,name);
    snprintf(name,sizeof name,"%s.b",key);
    const float *bias=dv_f32(m,name,N);
    const int K=C*k*k,kp=(K+31)&~31;
    if(!t||!bias||t->rows!=(unsigned)N) return -1;
    const void *weight=m->buf+t->offset;
    if(t->qtype==VQF_QT_F32){
        if(t->cols!=(unsigned)K) return -1;
        m->f32++;
        if(N==1 && k==1 && pad==0 && s==1){
            const float *w=weight;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int r=0;r<H*W;r++){
                float a=bias[0];
                for(int i=0;i<C;i++) a+=w[i]*x[r*C+i];
                y[r]=a;
            }
            return 0;
        }
        return dv_ref(x,y,H,W,C,N,k,s,pad,weight,NULL,bias);
    }
    snprintf(name,sizeof name,"%s.s",key);
    const float *scale=dv_f32(m,name,N);
    if(!scale || t->cols!=(unsigned)kp || N%8) return -1;
    m->q8++;
#if ST_HAVE_RVV && defined(_OPENMP)
    if(yolo_ime_on()){
        int OH=(H+2*pad-k)/s+1, OW=(W+2*pad-k)/s+1;
        float *scratch=malloc(((size_t)H*W+OH*OW)*4);
        int8_t *panel=malloc((size_t)4*16*kp);
        float *z=NULL;
        /* The patch projection is flattened HWC with K=588. The shared
         * fused gather requires a multiple of eight input channels. */
        if(C%8){
            if(k!=1||s!=1||pad!=0){free(scratch);free(panel);return -1;}
            z=calloc((size_t)H*W*kp,sizeof(float));
            if(z) for(int p=0;p<H*W;p++) memcpy(z+(size_t)p*kp,x+(size_t)p*C,C*4);
            x=z;C=kp;
        }
        if(!scratch||!panel||!x){free(scratch);free(panel);free(z);return -1;}
        yconv_ime_fused(x,C,H,W,k,k,s,s,pad,pad,OH,OW,kp,scratch,scratch+H*W,
                        panel,weight,scale,bias,N,OH*OW,0,y,1);
        free(z);free(scratch);free(panel);m->ime++;return 0;
    }
#endif
    return dv_ref(x,y,H,W,C,N,k,s,pad,weight,scale,bias);
}
static int dv_linear(DV *m,const char *key,const float *src,float *dst,int rows,int K,int N){
    return dv_conv(m,key,src,dst,1,rows,K,N,1,1,0);
}

#include "dav2_encoder.inc"
#include "dav2_head.inc"

int st_dav2_forward(DV *m,const float *rgb,size_t n,float *out,size_t size){
    if(!m||!rgb||!out||n!=(size_t)m->h*m->w*3||size!=(size_t)m->h*m->w)return -1;
    for(size_t i=0;i<n;i++)if(!isfinite(rgb[i]))return -1;
    m->q8=m->ime=m->f32=m->attn_ime=0;
    m->attn_ms=m->encode_ms=m->decode_ms=0.;
    size_t stride=(size_t)(m->h/14)*(m->w/14)*384;
    float *buf=malloc(4*stride*sizeof(float));
    if(!buf)return -1;
    float *taps[]={buf,buf+stride,buf+2*stride,buf+3*stride};
    double start=dv_now();
    int rc=dv_encode(m,rgb,m->h,m->w,taps);
    double split=dv_now();
    m->encode_ms=split-start;
    if(!rc)rc=dv_decode(m,taps,m->h,m->w,out);
    m->decode_ms=dv_now()-split;
    free(buf);
    if(rc || m->q8+m->f32!=81)return -1;
    for(size_t i=0;i<size;i++) if(!isfinite(out[i]))return -1;
    return 0;
}
