/* SIL stub: the LiteWing ESP32-S3 build options that change the flight code.
 * Motor type: Kconfig default for the drone targets is MOTOR_BRUSHED_720
 * (main/Kconfig.projbuild), which selects thrustBase 24000 / thrustMin 5000. */
#pragma once
#define CONFIG_MOTOR_BRUSHED_720 1
