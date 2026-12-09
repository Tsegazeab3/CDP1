/*
 * sil_api.c - runs the LiteWing's own flight code on a PC.
 *
 * The firmware files (planner, pptraj, PID controllers, motor mixing) are
 * compiled unchanged from LiteWing/components/core/crazyflie. This file only
 * plays the role of the firmware's main loop (stabilizer.c, 1 kHz) and of the
 * high-level commander (crtp_commander_high_level.c), so the Python simulator
 * can call the same code in the same order and at the same rates as the chip.
 *
 * Stage 1: the state estimate is the simulator's true state (no Kalman yet).
 */
#include <string.h>
#include <math.h>
#include "stabilizer_types.h"
#include "controller_pid.h"
#include "power_distribution.h"
#include "planner.h"
#include "math3d.h"

uint16_t sil_motor_ratio[4];        /* written by the motors.h stub */

static struct planner planner;
static setpoint_t setpoint;
static control_t control;
static state_t state;
static sensorData_t sensors;
static uint32_t tick;
static struct traj_eval last_goal;

void sil_init(void)
{
  memset(&setpoint, 0, sizeof(setpoint));
  memset(&control, 0, sizeof(control));
  memset(&state, 0, sizeof(state));
  memset(&sensors, 0, sizeof(sensors));
  memset(sil_motor_ratio, 0, sizeof(sil_motor_ratio));
  controllerPidInit();
  powerDistributionInit();
  plan_init(&planner);
  last_goal = traj_eval_zero();
  tick = 1;                         /* stabilizer.c starts at tick 1 */
}

static struct vec current_pos(void)
{
  return mkvec(state.position.x, state.position.y, state.position.z);
}

/* Same arguments as the high-level commander's TAKEOFF / GO_TO / LAND. */
int sil_takeoff(float height, float duration, float t)
{
  return plan_takeoff(&planner, current_pos(), radians(state.attitude.yaw),
                      height, radians(state.attitude.yaw), duration, t);
}

int sil_go_to(float x, float y, float z, float yaw_rad, float duration, float t)
{
  return plan_go_to(&planner, false, mkvec(x, y, z), yaw_rad, duration, t);
}

int sil_land(float height, float duration, float t)
{
  return plan_land(&planner, current_pos(), radians(state.attitude.yaw),
                   height, radians(state.attitude.yaw), duration, t);
}

void sil_stop(void) { plan_stop(&planner); }

int sil_is_finished(float t) { return plan_is_finished(&planner, t) ? 1 : 0; }

/* Mirrors crtpCommanderHighLevelGetSetpoint(). */
static void high_level_setpoint(float t)
{
  if (plan_is_stopped(&planner)) {
    memset(&setpoint, 0, sizeof(setpoint));   /* motors off, all modes disabled */
    return;
  }
  struct traj_eval ev = plan_current_goal(&planner, t);
  if (!is_traj_eval_valid(&ev)) {
    plan_stop(&planner);
    memset(&setpoint, 0, sizeof(setpoint));
    return;
  }
  setpoint.position.x = ev.pos.x;
  setpoint.position.y = ev.pos.y;
  setpoint.position.z = ev.pos.z;
  setpoint.velocity.x = ev.vel.x;
  setpoint.velocity.y = ev.vel.y;
  setpoint.velocity.z = ev.vel.z;
  setpoint.attitude.yaw = degrees(ev.yaw);
  setpoint.attitudeRate.roll = degrees(ev.omega.x);
  setpoint.attitudeRate.pitch = degrees(ev.omega.y);
  setpoint.attitudeRate.yaw = degrees(ev.omega.z);
  setpoint.mode.x = modeAbs;
  setpoint.mode.y = modeAbs;
  setpoint.mode.z = modeAbs;
  setpoint.mode.roll = modeDisable;
  setpoint.mode.pitch = modeDisable;
  setpoint.mode.yaw = modeAbs;
  setpoint.mode.quat = modeDisable;
  setpoint.acceleration.x = ev.acc.x;
  setpoint.acceleration.y = ev.acc.y;
  setpoint.acceleration.z = ev.acc.z;
  setpoint.velocity_body = false;
  last_goal = ev;
}

/*
 * One 1 kHz tick of stabilizerTask().
 * in[0..2]   position (m, world, z up)
 * in[3..5]   velocity (m/s, world)
 * in[6..8]   roll, pitch, yaw (deg, legacy CF2 convention: pitch inverted)
 * in[9..11]  gyro (deg/s, body x forward, y left, z up)
 * in[12..14] accelerometer (g, body)
 * out_motor  the four motor commands (0..65535), as given to motorsSetRatio()
 * out_goal   planner goal: x, y, z, yaw (rad)
 */
void sil_step(const float *in, float t, uint16_t *out_motor, float *out_goal)
{
  state.position = (point_t){ .timestamp = tick, .x = in[0], .y = in[1], .z = in[2] };
  state.velocity = (velocity_t){ .timestamp = tick, .x = in[3], .y = in[4], .z = in[5] };
  state.attitude = (attitude_t){ .timestamp = tick, .roll = in[6], .pitch = in[7], .yaw = in[8] };
  sensors.gyro = (Axis3f){ .x = in[9], .y = in[10], .z = in[11] };
  sensors.acc = (Axis3f){ .x = in[12], .y = in[13], .z = in[14] };

  high_level_setpoint(t);
  controllerPid(&control, &setpoint, &sensors, &state, tick);
  if (plan_is_stopped(&planner)) {
    memset(sil_motor_ratio, 0, sizeof(sil_motor_ratio));   /* powerStop() */
  } else {
    powerDistribution(&control);
  }

  memcpy(out_motor, sil_motor_ratio, sizeof(sil_motor_ratio));
  out_goal[0] = last_goal.pos.x;
  out_goal[1] = last_goal.pos.y;
  out_goal[2] = last_goal.pos.z;
  out_goal[3] = last_goal.yaw;
  tick++;
}
