/* SIL stub: debug prints go to stderr only when SIL_DEBUG is set. */
#pragma once
#include <stdio.h>
#include "config.h"
#ifdef SIL_DEBUG
#define DEBUG_PRINT(fmt, ...) fprintf(stderr, fmt, ##__VA_ARGS__)
#else
#define DEBUG_PRINT(fmt, ...) do {} while (0)
#endif
#define DEBUG_PRINTI DEBUG_PRINT
#define DEBUG_PRINTD DEBUG_PRINT
#define DEBUG_PRINTW DEBUG_PRINT
#define DEBUG_PRINTE DEBUG_PRINT
#define DEBUG_PRINT_LOCAL DEBUG_PRINT
