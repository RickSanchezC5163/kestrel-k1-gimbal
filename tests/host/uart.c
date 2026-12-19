#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "gimbal_uart.h"
#include "system.h"

HostUart uart;
HostTimer pwm;
int Check, Time_count;

void USART_ITConfig(HostUart *port, unsigned event, unsigned enable)
{
    assert(event == USART_IT_TXE);
    port->tx_enabled = enable;
}

int USART_GetITStatus(HostUart *port, unsigned event)
{
    return event == USART_IT_TXE && port->tx_enabled;
}

void USART_SendData(HostUart *port, unsigned byte)
{
    assert(port->tx_enabled);
    putchar(byte);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    Check = strcmp(argv[1], "check") == 0;
    Time_count = strcmp(argv[1], "boot") == 0 ? CONTROL_DELAY - 1 : CONTROL_DELAY;
    int byte;
    while ((byte = getchar()) != EOF) {
        uart.DR = byte;
        uart.SR = USART_SR_RXNE;
        Gimbal_UART1_IRQHandler();
        uart.SR = 0;
        while (uart.tx_enabled) Gimbal_UART1_IRQHandler();
    }
    fprintf(stderr, "%u %u\n", pwm.CCR1, pwm.CCR2);
    return 0;
}
