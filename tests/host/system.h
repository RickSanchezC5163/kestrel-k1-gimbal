#ifndef HOST_SYSTEM_H
#define HOST_SYSTEM_H

enum {
    RESET = 0, DISABLE = 0, ENABLE = 1, CONTROL_DELAY = 10,
    USART_SR_RXNE = 1, USART_SR_ORE = 2, USART_SR_FE = 4,
    USART_SR_NE = 8, USART_SR_PE = 16, USART_IT_TXE = 32
};

typedef struct { unsigned SR, DR, tx_enabled; } HostUart;
typedef struct { unsigned CCR1, CCR2; } HostTimer;
extern HostUart uart;
extern HostTimer pwm;
extern int Check;

#define USART1 (&uart)
#define TIM12 (&pwm)

void USART_ITConfig(HostUart *port, unsigned event, unsigned enable);
int USART_GetITStatus(HostUart *port, unsigned event);
void USART_SendData(HostUart *port, unsigned byte);

#endif
