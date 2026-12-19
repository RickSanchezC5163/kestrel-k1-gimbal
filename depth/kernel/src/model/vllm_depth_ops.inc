/* Included after the v4 YSlot helpers. Only the MiDaS subgraph uses these ops.
 * Its slots are numbered in topological order, each with one producer. */
static int depth_check_graph(const StYoloModel *m) {
    typedef struct { int c, h, w; } Dim;
    Dim dims[513];
    const int ih = (int)m->det.input_h, iw = (int)m->det.input_w;
    if (m->det.task != VQF_DET_TASK_DEPTH || m->det.n_classes != 1 ||
        ih < 32 || iw < 32 || ih > 1024 || iw > 1024 || (iw|ih) % 32 ||
        m->n_ops < 1 || m->n_ops > 512 || m->n_slots != m->n_ops + 1 ||
        m->det.n_ops != (uint32_t)m->n_ops) return -1;
    dims[0] = (Dim){3,ih,iw};
    int conv = 0;
    for (int i = 0; i < m->n_ops; i++) {
        const YOp *o = &m->ops[i];
        const uint32_t *p = o->prm;
        if (o->out != (uint32_t)i+1 || o->nin != (o->op==YOP_ADD ? 2u:1u)) return -1;
        for (unsigned j=0; j<o->nin; j++) if (o->ins[j]>=o->out) return -1;
        Dim d = dims[o->ins[0]];
        switch (o->op) {
        case YOP_CONV: {
            if (o->nparam!=12 || p[0]!=(uint32_t)conv || conv>m->max_cid ||
                p[1]>1 || !p[2] || p[2]>2 || p[3]!=p[2] || p[7] ||
                (p[8]!=1 && p[8]!=3 && p[8]!=5) || p[9]!=p[8] ||
                p[4]>p[8]/2 || p[5]>p[9]/2 || p[10]>p[8]/2 || p[11]>p[9]/2)
                return -1;
            int c=conv++, k=(int)p[8], oc=m->crow[c], g=(int)p[6];
            if (oc<1 || oc>4096 || (g!=1 && (g!=d.c || oc!=g))) return -1;
            int cols = d.c/g*k*k;
            if (m->ccol[c]!=cols || (!m->cw[c] && !m->cq[c])) return -1;
            size_t bytes = (size_t)oc*cols*sizeof(float);
            if (m->cq[c]) {
                if (g!=1 || !m->cs[c]) return -1;
                if ((m->clayout[c]==VQF_LAYOUT_CONV_IME_K1 && !(oc&7)) ||
                    m->clayout[c]==VQF_LAYOUT_CONV_HWC_TAP)
                    bytes=(size_t)oc*((cols+31)&~31);
                else if (!m->clayout[c]) bytes=(size_t)oc*cols;
                else return -1;
            } else if (m->clayout[c]) return -1;
            char nm[32];
            snprintf(nm,sizeof(nm),"c%04d_w",c);
            int wi=ytens_find(m,nm);
            if (wi<0 || m->tens[wi].bytes!=bytes || (m->tens[wi].off&3)) return -1;
            if (p[1] && !m->cb[c]) return -1;
            for (int j=0; j<2; j++) {
                if ((j && !m->cq[c]) || (!j && !p[1])) continue;
                snprintf(nm,sizeof(nm),"c%04d_%c",c,j?'s':'b');
                int bi=ytens_find(m,nm);
                if (bi<0 || m->tens[bi].bytes!=(size_t)oc*sizeof(float) ||
                    (m->tens[bi].off&3)) return -1;
            }
            d.c=oc;
            d.h=(d.h+(int)p[4]+(int)p[10]-k)/(int)p[2]+1;
            d.w=(d.w+(int)p[5]+(int)p[11]-k)/(int)p[3]+1;
            break;
        }
        case YOP_ADD: {
            Dim b=dims[o->ins[1]];
            if (o->nparam || d.c!=b.c || d.h!=b.h || d.w!=b.w) return -1;
            break;
        }
        case YOP_DEPTH_RELU:
            if (o->nparam!=1 || (p[0]!=6 && p[0]!=0)) return -1;
            break;
        case YOP_DEPTH_LINEAR:
            if (o->nparam) return -1;
            d.h*=2; d.w*=2;
            break;
        default: return -1;
        }
        if (d.h<1 || d.w<1 || d.w>iw || d.h>ih ||
            (size_t)d.h*d.w*d.c > (1u<<26)) return -1;
        dims[o->out]=d;
    }
    Dim out=dims[m->n_ops];
    return (out.c==1 && out.w==iw && out.h==ih && conv==97) ? 0 : -1;
}

static void depth_relu(const float *x, float *y, int n, int cap) {
#if ST_HAVE_RVV
    /* Balance the smaller feature maps across harts. Interleave independent
     * vectors so each load can overlap the previous clamp/store sequence. */
    const int lanes=(int)__riscv_vsetvlmax_e32m8();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n>=65536)
#endif
    for(int j=0;j<n;j+=2048) {
        const int end=n-j<2048?n:j+2048;
        int k=j;
        for (;k+2*lanes<=end;k+=2*lanes) {
            vfloat32m8_t a=__riscv_vle32_v_f32m8(x+k,lanes);
            vfloat32m8_t b=__riscv_vle32_v_f32m8(x+k+lanes,lanes);
            a=__riscv_vfmax_vf_f32m8(a,0.f,lanes);
            b=__riscv_vfmax_vf_f32m8(b,0.f,lanes);
            if(cap) {
                a=__riscv_vfmin_vf_f32m8(a,6.f,lanes);
                b=__riscv_vfmin_vf_f32m8(b,6.f,lanes);
            }
            __riscv_vse32_v_f32m8(y+k,a,lanes);
            __riscv_vse32_v_f32m8(y+k+lanes,b,lanes);
        }
        for (;k<end;) {
            size_t vl=__riscv_vsetvl_e32m8(end-k);
            vfloat32m8_t a=__riscv_vle32_v_f32m8(x+k,vl);
            a=__riscv_vfmax_vf_f32m8(a,0.f,vl);
            if(cap) a=__riscv_vfmin_vf_f32m8(a,6.f,vl);
            __riscv_vse32_v_f32m8(y+k,a,vl);
            k+=(int)vl;
        }
    }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n>=65536)
#endif
    for (int i=0;i<n;i++) {
        float a=x[i] < 0.f ? 0.f : x[i];
        y[i]=cap && a>6.f ? 6.f : a;
    }
#endif
}

/* ONNX linear/asymmetric 2x: even samples land exactly on source pixels.
 * Preserve HWC between IME convolutions, including the last row/column. */
static void depth_linear(const YSlot *s, float *y) {
    const int step=s->layout?s->c:1, planes=s->c/step, h=s->h,w=s->w;
    const int row=w*step;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(planes*h*row>=8192)
#endif
    for (int r=0;r<planes*h;r++) {
        const float *a=s->buf+(size_t)r*row;
        const float *b=(r%h==h-1)?a:a+row;
        float *u=y+(size_t)r*row*4, *v=u+2*row;
#if ST_HAVE_RVV
        if (step>1) {
            /* One vector spans channels at the same pixel. Carry the two
             * right samples into the next column instead of loading twice.
             * Keep the scalar addition tree, even at a replicated border. */
            for (int c=0;c<step;) {
                size_t vl=__riscv_vsetvl_e32m4(step-c);
                vfloat32m4_t left=__riscv_vle32_v_f32m4(a+c,vl);
                vfloat32m4_t down=__riscv_vle32_v_f32m4(b+c,vl);
                for (int i=c;i<row;i+=step) {
                    int k=i+step<row?i+step:i;
                    vfloat32m4_t right=__riscv_vle32_v_f32m4(a+k,vl);
                    vfloat32m4_t diag=__riscv_vle32_v_f32m4(b+k,vl);
                    vfloat32m4_t top=__riscv_vfadd_vv_f32m4(left,right,vl);
                    vfloat32m4_t bot=__riscv_vfadd_vv_f32m4(down,diag,vl);
                    vfloat32m4_t col=__riscv_vfadd_vv_f32m4(left,down,vl);
                    int j=2*i-c;
                    __riscv_vse32_v_f32m4(u+j,left,vl);
                    __riscv_vse32_v_f32m4(u+j+step,__riscv_vfmul_vf_f32m4(top,.5f,vl),vl);
                    __riscv_vse32_v_f32m4(v+j,__riscv_vfmul_vf_f32m4(col,.5f,vl),vl);
                    vfloat32m4_t sum=__riscv_vfadd_vv_f32m4(top,bot,vl);
                    __riscv_vse32_v_f32m4(v+j+step,__riscv_vfmul_vf_f32m4(sum,.25f,vl),vl);
                    left=right;
                    down=diag;
                }
                c+=(int)vl;
            }
            continue;
        }
#endif
        for (int j=0;j<w;j++) {
            const int i=j*step, k=(j+1==w)?i:i+step;
            for (int c=0;c<step;c++) {
                float left=a[i+c],right=a[k+c],down=b[i+c],diag=b[k+c];
                u[2*i+c]=left;
                u[2*i+step+c]=(left+right)*.5f;
                v[2*i+c]=(left+down)*.5f;
                v[2*i+step+c]=((left+right)+(down+diag))*.25f;
            }
        }
    }
}

#if ST_HAVE_RVV
/* Keep the activations in the native IME output layout right through each
 * depthwise layer. Repack only the small filter, once when loading the VQF. */
static int depth_pack_filters(StYoloModel *m) {
    m->depth_hw=(float **)calloc((size_t)m->max_cid+1,sizeof(float *));
    if (!m->depth_hw) return -1;
    for (int i=0;i<m->n_ops;i++) {
        const YOp *o=&m->ops[i];
        if (o->op!=YOP_CONV || o->prm[6]<=1) continue;
        const int c=o->prm[0], taps=m->ccol[c], C=m->crow[c];
        float *f=(float *)malloc((size_t)taps*C*sizeof(float));
        if (!f) return -1;
        for (int k=0;k<taps;k++)
            for (int j=0;j<C;j++) f[k*C+j]=m->cw[c][j*taps+k];
        m->depth_hw[c]=f;
    }
    return 0;
}
/* Four adjacent stride-1 outputs share one filter and K+3 input vectors
 * per row. Rotate register names, not data. LMUL=2 leaves room for the
 * four sums, four inputs and a filter even on 5x5 layers. */
static inline vfloat32m2_t depth_activate(vfloat32m2_t x,int act,size_t vl) {
    if (act) x=__riscv_vfmax_vf_f32m2(x,0.f,vl);
    return act==YACT_DEPTH_RELU6 ? __riscv_vfmin_vf_f32m2(x,6.f,vl) : x;
}

static inline void depth_dw_hwc4(const float *src,const float *wf,float *dst,
                                  int C,int row,int K,int rows,
                                  vfloat32m2_t init,size_t vl,int act) {
    vfloat32m2_t a=init,b=init,d=init,e=init;
    for(int r=0;r<rows;r++) {
        const float *p=src+(size_t)r*row, *w=wf+r*K*C;
        vfloat32m2_t i0=__riscv_vle32_v_f32m2(p,vl);
        vfloat32m2_t i1=__riscv_vle32_v_f32m2(p+C,vl);
        vfloat32m2_t i2=__riscv_vle32_v_f32m2(p+2*C,vl),i3;
#define DEPTH_DW_TAP(t,u,v,z,last) do {                                      \
        last=__riscv_vle32_v_f32m2(p+((t)+3)*C,vl);                           \
        vfloat32m2_t f=__riscv_vle32_v_f32m2(w+(t)*C,vl);                      \
        a=__riscv_vfmacc_vv_f32m2(a,u,f,vl); b=__riscv_vfmacc_vv_f32m2(b,v,f,vl); \
        d=__riscv_vfmacc_vv_f32m2(d,z,f,vl); e=__riscv_vfmacc_vv_f32m2(e,last,f,vl); \
    } while(0)
        DEPTH_DW_TAP(0,i0,i1,i2,i3);
        DEPTH_DW_TAP(1,i1,i2,i3,i0);
        DEPTH_DW_TAP(2,i2,i3,i0,i1);
        if(K==5) {
            DEPTH_DW_TAP(3,i3,i0,i1,i2);
            DEPTH_DW_TAP(4,i0,i1,i2,i3);
        }
#undef DEPTH_DW_TAP
    }
    __riscv_vse32_v_f32m2(dst,depth_activate(a,act,vl),vl);
    __riscv_vse32_v_f32m2(dst+C,depth_activate(b,act,vl),vl);
    __riscv_vse32_v_f32m2(dst+2*C,depth_activate(d,act,vl),vl);
    __riscv_vse32_v_f32m2(dst+3*C,depth_activate(e,act,vl),vl);
}

static void depth_dw_hwc(const YSlot *s,const float *filter,const float *bias,
                         int K,int sh,int ph,int pw,float *out,int OH,int OW,int act) {
    const int H=s->h,W=s->w,C=s->c;
    /* Tile channels so short maps (e.g. 9x12x1392) still fill all threads.
     * Reuse a channel slice of the filter across each output row. */
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if((size_t)C*OH*OW*K*K>=32768)
#endif
    for(int y=0;y<OH;y++) for(int cc=0;cc<C;cc+=64) {
        const int iy=y*sh-ph,ky0=iy<0?-iy:0,ky1=iy+K>H?H-iy:K;
        const int end=cc+64<C?cc+64:C;
        for(int c=cc;c<end;) {
            const size_t vl=__riscv_vsetvl_e32m2(end-c);
            vfloat32m2_t init=bias ? __riscv_vle32_v_f32m2(bias+c,vl)
                                    : __riscv_vfmv_v_f_f32m2(0.f,vl);
            for(int x=0;x<OW;) {
                const int ix=x*sh-pw;
                float *dst=out+((size_t)y*OW+x)*C+c;
                if(sh==1 && K>=3 && x+3<OW && ix>=0 && ix+K+3<=W) {
                    depth_dw_hwc4(s->buf+((size_t)(iy+ky0)*W+ix)*C+c,
                                  filter+ky0*K*C+c,dst,C,W*C,K,ky1-ky0,init,vl,act);
                    x+=4;
                    continue;
                }
                const int kx0=ix<0?-ix:0,kx1=ix+K>W?W-ix:K;
                vfloat32m2_t sum=init;
                for(int ky=ky0;ky<ky1;ky++) {
                    const float *p=s->buf+((size_t)(iy+ky)*W+(ix+kx0))*C+c;
                    const float *f=filter+(ky*K+kx0)*C+c;
                    if(!kx0 && kx1==K) {
                        for(int k=0;k<K*C;k+=C)
                            sum=__riscv_vfmacc_vv_f32m2(sum,__riscv_vle32_v_f32m2(p+k,vl),
                                                           __riscv_vle32_v_f32m2(f+k,vl),vl);
                    } else {
                        /* Match the original split multiply/add on clipped columns. */
                        for(int k=0;k<(kx1-kx0)*C;k+=C) {
                            vfloat32m2_t a=__riscv_vle32_v_f32m2(p+k,vl);
                            vfloat32m2_t b=__riscv_vle32_v_f32m2(f+k,vl);
                            sum=__riscv_vfadd_vv_f32m2(sum,__riscv_vfmul_vv_f32m2(a,b,vl),vl);
                        }
                    }
                }
                __riscv_vse32_v_f32m2(dst,depth_activate(sum,act,vl),vl);
                x++;
            }
            c+=(int)vl;
        }
    }
}

/* K1 head: a 1x1 projection to one scalar. Keep the same channel reduction
 * order as the F32 CHW kernel without a full activation transpose. */
static void depth_head_hwc(const YSlot *s,const float *w,float b,float *out) {
    int n=s->h*s->w, C=s->c;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i=0;i<n;i+=4) {
        const float *a=s->buf+(size_t)i*C;
        if(i+4<=n) {
            float p=b,q=b,r=b,t=b;
            for (int c=0;c<C;c++) {
                p=fmaf(a[c],w[c],p); q=fmaf(a[c+C],w[c],q);
                r=fmaf(a[c+2*C],w[c],r); t=fmaf(a[c+3*C],w[c],t);
            }
            out[i]=p; out[i+1]=q; out[i+2]=r; out[i+3]=t;
        } else {
            for(int j=i;j<n;j++) {
                float acc=b;
                for (int c=0;c<C;c++) acc=fmaf(s->buf[j*C+c],w[c],acc);
                out[j]=acc;
            }
        }
    }
}
#endif
