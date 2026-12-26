#include "api.h"

#include <memory>

#include "network.h"

struct world_play {
    world::Table table;
    world::Mind mind;
    world::State state;
};

extern "C" {

world_play* world_open(const uint16_t* weights, int count) {
    try {
        return new world_play{{}, world::Mind(world::Weights({weights, std::size_t(count)})), {}};
    } catch (const std::exception&) {
        return nullptr;
    }
}

void world_close(world_play* play) { delete play; }

void world_get_table(const world_play* play, double state[10]) {
    const world::Table& t = play->table;
    const double numbers[] = {t.joints[0], t.joints[1], t.rates[0], t.rates[1], t.puck.x, t.puck.y, t.speed.x, t.speed.y, t.ring.x, t.ring.y};
    std::copy(std::begin(numbers), std::end(numbers), state);
}

void world_set_table(world_play* play, const double s[10]) {
    world::Table& t = play->table;
    t.joints = {s[0], s[1]};
    t.rates = {s[2], s[3]};
    t.puck = {s[4], s[5]};
    t.speed = {s[6], s[7]};
    t.ring = {s[8], s[9]};
}

void world_step(world_play* play, const float command[2]) { play->table.step(command); }
double world_reward(const world_play* play) { return play->table.reward(); }
void world_draw(const world_play* play, uint8_t* picture) { play->table.draw(picture); }
void world_reach(const world_play* play, double x, double y, float command[2]) { play->table.reach({x, y}, command); }

void mind_begin(world_play* play, const uint8_t* picture) { play->state = play->mind.begin(picture); }
void mind_see(world_play* play, const float command[2], const uint8_t* picture) {
    play->state = play->mind.see(play->state, command, picture);
}
void mind_dream(world_play* play, const float command[2]) { play->state = play->mind.dream(play->state, command); }
void mind_paint(const world_play* play, uint8_t* picture) { play->mind.paint(play->state, picture); }
void mind_dots(const world_play* play, float dots[32]) { std::copy(play->state.dots.begin(), play->state.dots.end(), dots); }
void mind_act(const world_play* play, float command[2]) { play->mind.act(play->state, command); }
double mind_reward(const world_play* play) { return play->mind.reward(play->state); }

}  // extern "C"
