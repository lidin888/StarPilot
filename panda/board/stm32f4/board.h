// ///////////////////////////////////////////////////////////// //
// Hardware abstraction layer for all different supported boards //
// ///////////////////////////////////////////////////////////// //
#include "board/boards/board_declarations.h"
#include "board/boards/unused_funcs.h"

// ///// Board definition and detection ///// //
#include "board/stm32f4/lladc.h"
#include "board/drivers/harness.h"
#include "board/drivers/fan.h"
#include "board/stm32f4/llfan.h"
#include "board/drivers/clock_source.h"
#include "board/boards/white.h"
#include "board/boards/grey.h"
#include "board/boards/black.h"
#include "board/boards/uno.h"
#include "board/boards/dos.h"

void detect_board_type(void) {
  set_gpio_output(GPIOC, 14, 1);
  set_gpio_output(GPIOC, 5, 1);

  // SPI lines floating: white (TODO: is this reliable? Not really, we have to enable ESP/GPS to be able to detect this on the UART)
  if(!detect_with_pull(GPIOB, 1, PULL_UP) && !detect_with_pull(GPIOB, 7, PULL_UP)){
    hw_type = HW_TYPE_DOS;
    current_board = &board_dos;
  } else if((detect_with_pull(GPIOA, 4, PULL_DOWN)) || (detect_with_pull(GPIOA, 5, PULL_DOWN)) ||
            (detect_with_pull(GPIOA, 6, PULL_DOWN)) || (detect_with_pull(GPIOA, 7, PULL_DOWN))){
    hw_type = HW_TYPE_WHITE_PANDA;
    current_board = &board_white;
  } else if(detect_with_pull(GPIOA, 13, PULL_DOWN)) { // Rev AB deprecated, so no pullup means black. In REV C, A13 is pulled up to 5V with a 10K
    hw_type = HW_TYPE_GREY_PANDA;
    current_board = &board_grey;
  } else if(!detect_with_pull(GPIOB, 15, PULL_UP)) {
    hw_type = HW_TYPE_UNO;
    current_board = &board_uno;
  } else {
    // Black Panda (黑熊)
    hw_type = HW_TYPE_BLACK;
    current_board = &board_black;
  }

  // Return A13 to the alt mode to fix SWD
  set_gpio_alternate(GPIOA, 13, GPIO_AF0_SWJ);
}
