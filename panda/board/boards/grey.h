#pragma once

#include "board_declarations.h"

// //////////////////// //
// Grey Panda (STM32F4) //
// //////////////////// //

// Most hardware functionality is similar to white panda

board board_grey = {
  .harness_config = &white_harness_config,
  .led_GPIO = {GPIOC, GPIOC, GPIOC},
  .led_pin = {9, 7, 6},
  .led_pwm_channels = {0, 0, 0},
  .has_spi = false,
  .has_fan = false,
  .avdd_mV = 3300U,
  .fan_stall_recovery = false,
  .fan_enable_cooldown_time = 0U,
  .init = white_grey_init,
  .enable_can_transceiver = white_enable_can_transceiver,
  .set_can_mode = white_set_can_mode,
  .read_voltage_mV = white_read_voltage_mV,
  .read_current_mA = white_read_current_mA,
  .set_ir_power = unused_set_ir_power,
  .set_fan_enabled = unused_set_fan_enabled,
  .set_siren = unused_set_siren,
  .set_bootkick = unused_set_bootkick,
  .read_som_gpio = unused_read_som_gpio,
  .set_amp_enabled = unused_set_amp_enabled
};
