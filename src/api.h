/* One table and one dreamer for other languages: Python uses them as a shared library, and the browser as WebAssembly. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct world_play world_play;

/* `weights` are 16-bit floating point numbers. A null pointer means that the file does not fit. */
world_play* world_open(const uint16_t* weights, int count);
void world_close(world_play* play);

/* The table: joints, rates, puck, speed and ring, two numbers each. It can be read and written. */
void world_get_table(const world_play* play, double state[10]);
void world_set_table(world_play* play, const double state[10]);
void world_step(world_play* play, const float command[2]);
double world_reward(const world_play* play);
/* What the camera sees: 64 rows of 64 pixels with red, green and blue. */
void world_draw(const world_play* play, uint8_t* picture);
/* The command that brings the paddle toward a place. */
void world_reach(const world_play* play, double x, double y, float command[2]);

/* The mind has a memory of its own. It begins with a first picture, and `command` is what was done before the next one. */
void mind_begin(world_play* play, const uint8_t* picture);
void mind_see(world_play* play, const float command[2], const uint8_t* picture);
void mind_dream(world_play* play, const float command[2]);
void mind_paint(const world_play* play, uint8_t* picture);
/* The places of the 16 dots that it watches: right and down, from -1 to 1. */
void mind_dots(const world_play* play, float dots[32]);
void mind_act(const world_play* play, float command[2]);
double mind_reward(const world_play* play);

#ifdef __cplusplus
}
#endif
