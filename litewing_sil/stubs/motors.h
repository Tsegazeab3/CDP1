/* SIL stub: motor outputs are captured for the physics model instead of PWM pins. */
#pragma once
#include <stdint.h>
#include <stdbool.h>
#define NBR_OF_MOTORS 4
#define MOTOR_M1 0
#define MOTOR_M2 1
#define MOTOR_M3 2
#define MOTOR_M4 3
typedef struct { int dummy; } MotorPerifDef;
extern uint16_t sil_motor_ratio[NBR_OF_MOTORS];
static inline void motorsInit(const MotorPerifDef **m) { (void)m; }
static inline bool motorsTest(void) { return true; }
static inline void motorsSetRatio(uint32_t id, uint16_t ratio) { sil_motor_ratio[id] = ratio; }
