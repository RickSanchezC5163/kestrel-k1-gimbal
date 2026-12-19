#include "gimbal_uart.h"
#include "system.h"
#include <string.h>

extern int Time_count;

/* UART1 is owned by the gimbal in Tank mode. TXE drains replies without
 * waiting inside the interrupt. Only one request may be outstanding. */
static char input[10];
static unsigned int received;
static int collecting;
static char reply[12];
static unsigned int tx_next, tx_size;

static unsigned int crc8(const char *data, unsigned int length)
{
    unsigned int crc = 0, i, bit;
    for (i = 0; i < length; ++i) {
        crc ^= (unsigned char)data[i];
        for (bit = 0; bit < 8; ++bit)
            crc = ((crc << 1) ^ ((crc & 128) ? 7 : 0)) & 255;
    }
    return crc;
}

static int pulse(const char *digits)
{
    int value = 0, i;
    for (i = 0; i < 4; ++i) {
        if (digits[i] < '0' || digits[i] > '9') return -1;
        value = value * 10 + digits[i] - '0';
    }
    return value;
}

static void finish_request(void)
{
    static const char hex[] = "0123456789ABCDEF";
    unsigned int crc;
    int pan, tilt;
    if (tx_next < tx_size) return;
    if (received == 1 && input[0] == '?') {
        memcpy(reply, "!GIMBAL1\n", 9);
        tx_size = 9;
    } else {
        if (received != sizeof(input) || Check || Time_count < CONTROL_DELAY) return;
        crc = crc8(input, 8);
        if (input[8] != hex[crc >> 4] || input[9] != hex[crc & 15]) return;
        pan = pulse(input);
        tilt = pulse(input + 4);
        if (pan < 500 || pan > 2500 || tilt < 500 || tilt > 2500) return;
        TIM12->CCR1 = pan;
        TIM12->CCR2 = tilt;
        reply[0] = '!';
        memcpy(reply + 1, input, sizeof(input));
        reply[11] = '\n';
        tx_size = sizeof(reply);
    }
    tx_next = 0;
    USART_ITConfig(USART1, USART_IT_TXE, ENABLE);
}

static void receive_byte(char byte)
{
    if (byte == '@') {
        received = 0;
        collecting = 1;
    } else if (collecting) {
        if (byte == '\n') {
            collecting = 0;
            finish_request();
        } else if (received < sizeof(input)) {
            input[received++] = byte;
        } else {
            collecting = 0;
        }
    }
}

void Gimbal_UART1_IRQHandler(void)
{
    unsigned int status = USART1->SR;
    if (status & (USART_SR_RXNE | USART_SR_ORE | USART_SR_FE | USART_SR_NE | USART_SR_PE)) {
        char byte = (char)USART1->DR;
        if (status & (USART_SR_ORE | USART_SR_FE | USART_SR_NE | USART_SR_PE))
            collecting = 0;
        else
            receive_byte(byte);
    }
    if (USART_GetITStatus(USART1, USART_IT_TXE) != RESET) {
        USART_SendData(USART1, (unsigned char)reply[tx_next++]);
        if (tx_next == tx_size)
            USART_ITConfig(USART1, USART_IT_TXE, DISABLE);
    }
}
