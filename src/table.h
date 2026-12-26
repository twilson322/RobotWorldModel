/* The robot arm, the puck and the ring. The same rules as world/table.py, for one table. */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace world {

struct Vec {
    double x = 0, y = 0;
    Vec operator+(Vec o) const { return {x + o.x, y + o.y}; }
    Vec operator-(Vec o) const { return {x - o.x, y - o.y}; }
    Vec operator*(double s) const { return {x * s, y * s}; }
    double dot(Vec o) const { return x * o.x + y * o.y; }
    double size() const { return std::hypot(x, y); }
};

inline constexpr int kPixels = 64;
inline constexpr float kTableColor[3] = {232, 220, 196};

class Table {
public:
    static constexpr double kUpper = 0.85, kLower = 0.75;  // m, the two parts of the arm
    static constexpr double kEdge = 1.0;                   // m, from the middle to each wall
    static constexpr double kPaddle = 0.11, kPuck = 0.10, kRing = 0.22;  // m, radii
    static constexpr Vec kShoulder = {0.0, -1.15};

    std::array<double, 2> joints{}, rates{};  // rad and rad/s
    Vec puck, speed, ring;

    Vec elbow() const { return kShoulder + Vec{std::cos(joints[0]), std::sin(joints[0])} * kUpper; }
    Vec paddle() const {
        const double both = joints[0] - joints[1];
        return elbow() + Vec{std::cos(both), std::sin(both)} * kLower;
    }

    /* One decision of 0.1 s. Commands go from -1 to 1 for each joint. */
    void step(const float command[2]) {
        for (int k = 0; k < kSteps; k++) {
            for (int j = 0; j < 2; j++) {
                const double wanted = std::clamp<double>(command[j], -1, 1) * kFastest[j];
                rates[j] += (wanted - rates[j]) * kTime / kMotorLag;
                joints[j] += rates[j] * kTime;
                if (joints[j] < kLow[j] || joints[j] > kHigh[j]) rates[j] = 0;
                joints[j] = std::clamp(joints[j], kLow[j], kHigh[j]);
            }
            slide();
            bounce_off_paddle();
            bounce_off_walls();
        }
    }

    /* 1 while the puck is in the ring, and less the farther it is. */
    double reward() const {
        const double distance = (puck - ring).size();
        return distance < kRing - kPuck / 2 ? 1.0 : 0.5 * std::exp(-2 * distance);
    }

    /* The command that brings the paddle toward a place. */
    void reach(Vec place, float command[2]) const {
        const Vec wanted = (place - paddle()) * 6;
        const double first = joints[0], both = joints[0] - joints[1];
        const Vec lower = Vec{-std::sin(both), std::cos(both)} * kLower;
        const Vec by[2] = {Vec{-std::sin(first), std::cos(first)} * kUpper + lower, lower * -1};
        const double a = by[0].dot(by[0]) + kSoft, b = by[0].dot(by[1]), d = by[1].dot(by[1]) + kSoft;
        const double p = by[0].dot(wanted), q = by[1].dot(wanted), whole = a * d - b * b;
        command[0] = static_cast<float>(std::clamp((d * p - b * q) / whole / kFastest[0], -1.0, 1.0));
        command[1] = static_cast<float>(std::clamp((a * q - b * p) / whole / kFastest[1], -1.0, 1.0));
    }

    /* What the camera sees: rows of red, green and blue. */
    void draw(std::uint8_t* picture) const {
        const Vec bend = elbow(), hand = paddle();
        for (int row = 0; row < kPixels; row++)
            for (int column = 0; column < kPixels; column++) {
                const Vec p = {(2 * (column + 0.5) / kPixels - 1) * kView, -(2 * (row + 0.5) / kPixels - 1) * kView};
                float color[3] = {kTableColor[0], kTableColor[1], kTableColor[2]};
                paint(color, 0.035 - std::abs((p - ring).size() - kRing), {214, 69, 65});
                paint(color, kPuck - (p - puck).size(), {32, 52, 74});
                paint(color, 0.05 - to_segment(p, kShoulder, bend), {240, 163, 48});
                paint(color, 0.04 - to_segment(p, bend, hand), {240, 163, 48});
                paint(color, kPaddle - (p - hand).size(), {24, 126, 120});
                for (float part : color) *picture++ = static_cast<std::uint8_t>(part);
            }
    }

private:
    static constexpr double kFastest[2] = {1.4, 1.9};  // rad/s
    static constexpr double kLow[2] = {0.15, 0.25}, kHigh[2] = {3.14159265358979323846 - 0.05, 2.75};
    static constexpr double kMotorLag = 0.08;
    static constexpr double kBounceWall = 0.6, kBouncePaddle = 0.2;
    static constexpr double kFriction = 0.6, kDrag = 1.2;
    static constexpr int kSteps = 20;
    static constexpr double kTime = 0.1 / kSteps;
    static constexpr double kSoft = 0.02;  // keeps the arm calm when it is stretched out
    static constexpr double kView = 1.05;  // m, the camera sees a bit more than the table

    void slide() {
        const double size = speed.size();
        speed = speed * (std::max(size - (kFriction + kDrag * size) * kTime, 0.0) / std::max(size, 1e-9));
        puck = puck + speed * kTime;
    }

    Vec paddle_speed() const {
        const double first = joints[0], both = joints[0] - joints[1];
        return Vec{-std::sin(first), std::cos(first)} * (kUpper * rates[0]) +
               Vec{-std::sin(both), std::cos(both)} * (kLower * (rates[0] - rates[1]));
    }

    void bounce_off_paddle() {
        const Vec apart = puck - paddle();
        const double distance = apart.size();
        if (distance >= kPaddle + kPuck) return;
        const Vec away = apart * (1 / std::max(distance, 1e-9));
        const double closing = (speed - paddle_speed()).dot(away);
        if (closing < 0) speed = speed - away * ((1 + kBouncePaddle) * closing);
        puck = paddle() + away * (kPaddle + kPuck);
    }

    void bounce_off_walls() {
        constexpr double kLimit = kEdge - kPuck;
        if (std::abs(puck.x) > kLimit && puck.x * speed.x > 0) speed.x *= -kBounceWall;
        if (std::abs(puck.y) > kLimit && puck.y * speed.y > 0) speed.y *= -kBounceWall;
        puck = {std::clamp(puck.x, -kLimit, kLimit), std::clamp(puck.y, -kLimit, kLimit)};
    }

    static double to_segment(Vec p, Vec begin, Vec end) {
        const Vec along = end - begin;
        const double share = std::clamp((p - begin).dot(along) / along.dot(along), 0.0, 1.0);
        return (p - begin - along * share).size();
    }

    static void paint(float (&color)[3], double inside, std::array<float, 3> ink) {
        constexpr double kBlur = 2.1 / kPixels;  // m, the width of one pixel
        const auto share = static_cast<float>(std::clamp(inside / kBlur + 0.5, 0.0, 1.0));
        for (int k = 0; k < 3; k++) color[k] = color[k] * (1 - share) + share * ink[k];
    }
};

}  // namespace world
