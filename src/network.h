/* The world model and the agent, only for running them: the same steps as world/eye.py, model.py and agent.py, for one table. */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "table.h"

namespace world {

using Numbers = std::vector<float>;

/* Reads the weights in the order in which they were saved. They are 16-bit numbers, which are precise enough. */
class Weights {
public:
    explicit Weights(std::span<const std::uint16_t> halves) : halves_(halves) {}

    Numbers next(std::size_t count) {
        if (at_ + count > halves_.size()) throw std::runtime_error("the file of weights ends too early");
        Numbers numbers(count);
        for (float& number : numbers) number = whole(halves_[at_++]);
        return numbers;
    }
    bool finished() const { return at_ == halves_.size(); }

private:
    static float whole(std::uint16_t half) {
        const int exponent = half >> 10 & 31, fraction = half & 1023;
        const float size = exponent ? std::ldexp(1024.0f + fraction, exponent - 25) : std::ldexp(float(fraction), -24);
        return half >> 15 ? -size : size;
    }

    std::span<const std::uint16_t> halves_;
    std::size_t at_ = 0;
};

inline float silu(float x) { return x / (1 + std::exp(-x)); }
inline float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }

/* All inputs meet all outputs. */
class Dense {
public:
    Dense(Weights& weights, int inputs, int outputs)
        : inputs_(inputs), outputs_(outputs), matrix_(weights.next(std::size_t(inputs) * outputs)), bias_(weights.next(outputs)) {}

    Numbers operator()(std::span<const float> in) const {
        Numbers out = bias_;
        for (int i = 0; i < inputs_; i++) {
            const float value = in[i];
            const float* column = &matrix_[std::size_t(i) * outputs_];
            for (int o = 0; o < outputs_; o++) out[o] += value * column[o];
        }
        return out;
    }

private:
    int inputs_, outputs_;
    Numbers matrix_, bias_;  // the matrix is saved input by input, because sums over outputs are faster
};

/* Brings a layer to mean 0 and size 1, then scales every channel. */
class Norm {
public:
    Norm(Weights& weights, int channels) : scale_(weights.next(channels)), shift_(weights.next(channels)) {}

    void operator()(Numbers& values) const {
        double sum = 0, squares = 0;
        for (float value : values) sum += value;
        const double mean = sum / double(values.size());
        for (float value : values) squares += (value - mean) * (value - mean);
        const auto factor = static_cast<float>(1 / std::sqrt(squares / double(values.size()) + 1e-5));
        const std::size_t channels = scale_.size();
        for (std::size_t k = 0; k < values.size(); k++)
            values[k] = (values[k] - float(mean)) * factor * scale_[k % channels] + shift_[k % channels];
    }

private:
    Numbers scale_, shift_;
};

/* A dense layer, a norm and a curve. */
class Layer {
public:
    Layer(Weights& weights, int inputs, int outputs) : dense_(weights, inputs, outputs), norm_(weights, outputs) {}

    Numbers operator()(std::span<const float> in) const {
        Numbers out = dense_(in);
        norm_(out);
        for (float& value : out) value = silu(value);
        return out;
    }

private:
    Dense dense_;
    Norm norm_;
};

/* A picture with the channels of each pixel next to each other. */
struct Image {
    int side, channels;
    Numbers values;
};

class Convolution {
public:
    Convolution(Weights& weights, int inputs, int outputs, int kernel, int stride)
        : inputs_(inputs), outputs_(outputs), kernel_(kernel), stride_(stride),
          weights_(weights.next(std::size_t(kernel) * kernel * inputs * outputs)), bias_(weights.next(outputs)) {}

    Image operator()(const Image& in) const {
        const int padding = kernel_ / 2;
        const int side = in.side / stride_;
        Image out{side, outputs_, Numbers(std::size_t(side) * side * outputs_)};
        for (int row = 0; row < side; row++)
            for (int column = 0; column < side; column++) {
                float* target = &out.values[(std::size_t(row) * side + column) * outputs_];
                std::copy(bias_.begin(), bias_.end(), target);
                for (int ky = 0; ky < kernel_; ky++)
                    for (int kx = 0; kx < kernel_; kx++) {
                        const int y = row * stride_ + ky - padding, x = column * stride_ + kx - padding;
                        if (y < 0 || x < 0 || y >= in.side || x >= in.side) continue;
                        const float* source = &in.values[(std::size_t(y) * in.side + x) * inputs_];
                        const float* weight = &weights_[(std::size_t(ky) * kernel_ + kx) * inputs_ * outputs_];
                        for (int i = 0; i < inputs_; i++, weight += outputs_)
                            for (int o = 0; o < outputs_; o++) target[o] += source[i] * weight[o];
                    }
            }
        return out;
    }

private:
    int inputs_, outputs_, kernel_, stride_;
    Numbers weights_, bias_;  // saved as row, column, input, output
};

/* A convolution, a norm and a curve. */
class Mix {
public:
    Mix(Weights& weights, int inputs, int outputs, int stride = 1)
        : convolution_(weights, inputs, outputs, 5, stride), norm_(weights, outputs) {}

    Image operator()(const Image& in) const {
        Image out = convolution_(in);
        norm_(out.values);
        for (float& value : out.values) value = silu(value);
        return out;
    }

private:
    Convolution convolution_;
    Norm norm_;
};

inline constexpr int kDots = 16, kNumbers = 2 * kDots, kFine = kPixels / 2, kWidth = 24;
inline constexpr int kCommands = 2, kMemory = 256, kHidden = 256;

/* The middle of a pixel on the maps of the dots, from -1 to 1. */
inline float axis(int k) { return (k + 0.5f) / kFine * 2 - 1; }

/* How much brighter each color has to be for the table to look as it did in training. Most of a picture is table. */
inline std::array<float, 3> even_light(const std::uint8_t* picture) {
    constexpr int kCount = kPixels * kPixels;
    std::array<float, 3> light{};
    std::vector<std::uint8_t> values(kCount);
    for (int color = 0; color < 3; color++) {
        for (int k = 0; k < kCount; k++) values[k] = picture[3 * k + color];
        const auto middle = values.begin() + (kCount - 1) / 2;
        std::nth_element(values.begin(), middle, values.end());
        light[color] = kTableColor[color] / std::max(1.0f, float(*middle));
    }
    return light;
}

/* Turns a picture into the places of the dots. */
class Eye {
public:
    explicit Eye(Weights& w) : first_(w, 3, kWidth, 2), second_(w, kWidth, kWidth), third_(w, kWidth, kWidth), last_(w, kWidth, kDots, 1, 1) {}

    Numbers operator()(const std::uint8_t* picture) const {
        Image image{kPixels, 3, Numbers(std::size_t(kPixels) * kPixels * 3)};
        const std::array<float, 3> light = even_light(picture);
        for (std::size_t k = 0; k < image.values.size(); k++)
            image.values[k] = std::min(picture[k] * light[k % 3], 255.0f) / 255.0f - 0.5f;
        const Numbers maps = last_(third_(second_(first_(image)))).values;
        Numbers dots(kNumbers);
        for (int dot = 0; dot < kDots; dot++) {
            float most = maps[dot];
            for (std::size_t k = dot; k < maps.size(); k += kDots) most = std::max(most, maps[k]);
            double sum = 0, x = 0, y = 0;
            for (int row = 0; row < kFine; row++)
                for (int column = 0; column < kFine; column++) {
                    const double chance = std::exp(maps[(std::size_t(row) * kFine + column) * kDots + dot] - most);
                    sum += chance;
                    x += chance * axis(column);
                    y += chance * axis(row);
                }
            dots[2 * dot] = float(x / sum);
            dots[2 * dot + 1] = float(y / sum);
        }
        return dots;
    }

private:
    Mix first_, second_, third_;
    Convolution last_;
};

/* Draws a picture from nothing but the places of the dots. */
class Painter {
public:
    explicit Painter(Weights& w) : first_(w, kDots, kWidth), second_(w, kWidth, kWidth), third_(w, kWidth, kWidth), last_(w, kWidth, 12, 3, 1) {}

    void operator()(const Numbers& dots, std::uint8_t* picture) const {
        constexpr float kDotSize = 0.075f;
        Image image{kFine, kDots, Numbers(std::size_t(kFine) * kFine * kDots)};
        const auto near = [](float place, int k) { return std::exp(-std::pow((axis(k) - place) / kDotSize, 2.0f)); };
        for (int row = 0; row < kFine; row++)
            for (int column = 0; column < kFine; column++)
                for (int dot = 0; dot < kDots; dot++)
                    image.values[(std::size_t(row) * kFine + column) * kDots + dot] = near(dots[2 * dot], column) * near(dots[2 * dot + 1], row);
        image = last_(third_(second_(first_(image))));
        // Every place on the small map holds four pixels, color by color.
        for (int row = 0; row < kPixels; row++)
            for (int column = 0; column < kPixels; column++)
                for (int color = 0; color < 3; color++) {
                    const int part = 4 * color + 2 * (row % 2) + column % 2;
                    const float value = image.values[(std::size_t(row / 2) * kFine + column / 2) * 12 + part];
                    *picture++ = static_cast<std::uint8_t>(std::clamp(255 * (value + 0.5f), 0.0f, 255.0f));
                }
    }

private:
    Mix first_, second_, third_;
    Convolution last_;
};

/* Two layers and an answer. */
class Head {
public:
    Head(Weights& w, int inputs, int outputs) : first_(w, inputs, kHidden), second_(w, kHidden, kHidden), last_(w, kHidden, outputs) {}
    Numbers operator()(std::span<const float> in) const { return last_(second_(first_(in))); }

private:
    Layer first_, second_;
    Dense last_;
};

/* The part of a GRU that decides what to keep and what to replace. */
class Memory {
public:
    explicit Memory(Weights& w) : from_input_(w, kNumbers + kCommands, 3 * kMemory), from_memory_(w, kMemory, 3 * kMemory) {}

    Numbers operator()(const Numbers& input, const Numbers& memory) const {
        const Numbers a = from_input_(input), b = from_memory_(memory);
        Numbers next(kMemory);
        for (int k = 0; k < kMemory; k++) {
            const float reset = sigmoid(a[k] + b[k]), keep = sigmoid(a[kMemory + k] + b[kMemory + k]);
            const float fresh = std::tanh(a[2 * kMemory + k] + reset * b[2 * kMemory + k]);
            next[k] = (1 - keep) * fresh + keep * memory[k];
        }
        return next;
    }

private:
    Dense from_input_, from_memory_;
};

struct State {
    Numbers memory = Numbers(kMemory), dots;

    Numbers joined() const { return join(memory, dots); }
    static Numbers join(Numbers first, std::span<const float> second) {
        first.insert(first.end(), second.begin(), second.end());
        return first;
    }
};

class Mind {
public:
    explicit Mind(Weights weights) : Mind(weights, 0) {
        if (!weights.finished()) throw std::runtime_error("the file of weights is too long");
    }

    State begin(const std::uint8_t* picture) const { return {Numbers(kMemory), eye_(picture)}; }

    /* One decision further without looking. */
    State dream(const State& state, const float command[2]) const {
        State next{remember_(State::join(state.dots, {command, kCommands}), state.memory), state.dots};
        const Numbers moves = move_(next.joined());
        for (int k = 0; k < kNumbers; k++) next.dots[k] += 0.1f * moves[k];
        return next;
    }

    /* One decision further, and then a look at the picture. */
    State see(const State& state, const float command[2], const std::uint8_t* picture) const {
        return {remember_(State::join(state.dots, {command, kCommands}), state.memory), eye_(picture)};
    }

    void paint(const State& state, std::uint8_t* picture) const { painter_(state.dots, picture); }
    float reward(const State& state) const { return reward_(state.dots)[0]; }

    void act(const State& state, float command[2]) const {
        const Numbers out = act_(state.joined());
        for (int k = 0; k < kCommands; k++) command[k] = std::tanh(out[k]);
    }

private:
    // The members are read from the file in this order.
    Mind(Weights& w, int)
        : eye_(w), painter_(w), remember_(w), move_(w, kMemory + kNumbers, kNumbers), reward_(w, kNumbers, 1),
          act_(w, kMemory + kNumbers, 2 * kCommands) {}

    Eye eye_;
    Painter painter_;
    Memory remember_;
    Head move_, reward_, act_;
};

}  // namespace world
