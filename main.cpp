#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

struct Point {
    double x, y;
    int label;
};

std::vector<Point> moons(int pairs, std::mt19937& rng) {
    std::uniform_real_distribution<double> angle(0, std::acos(-1.0));
    std::normal_distribution<double> noise(0, 0.12);
    std::vector<Point> points;
    for (int i = 0; i < pairs; ++i) {
        double a = angle(rng);
        double b = angle(rng);
        points.push_back({std::cos(a) + noise(rng), std::sin(a) + noise(rng), 0});
        points.push_back({1 - std::cos(b) + noise(rng), 0.5 - std::sin(b) + noise(rng), 1});
    }
    return points;
}

class Network {
    struct Neuron {
        double wx, wy, bias, out;
    };

    static constexpr size_t width = 12;
    std::array<Neuron, width> hidden;
    double bias = 0;
    using Activations = std::array<double, width>;

    double forward(double x, double y, Activations& h) const {
        double score = bias;
        for (size_t i = 0; i < hidden.size(); ++i) {
            const auto& n = hidden[i];
            h[i] = std::tanh(n.wx * x + n.wy * y + n.bias);
            score += n.out * h[i];
        }
        return 1 / (1 + std::exp(-score));
    }

public:
    explicit Network(std::mt19937& rng) {
        std::uniform_real_distribution<double> weight(-0.8, 0.8);
        for (auto& n : hidden)
            n = {weight(rng), weight(rng), 0, weight(rng)};
    }

    double predict(double x, double y) const {
        Activations h;
        return forward(x, y, h);
    }

    void train(const Point& p, double rate) {
        Activations h;
        double step = rate * (forward(p.x, p.y, h) - p.label);
        bias -= step;
        for (size_t i = 0; i < hidden.size(); ++i) {
            auto& n = hidden[i];
            double delta = step * n.out * (1 - h[i] * h[i]);
            n.wx -= delta * p.x;
            n.wy -= delta * p.y;
            n.bias -= delta;
            n.out -= step * h[i];
        }
    }
};

int main() {
    std::mt19937 rng(42);
    auto training = moons(500, rng);
    auto test = moons(200, rng);
    Network net(rng);

    for (int epoch = 0; epoch < 100; ++epoch) {
        std::shuffle(training.begin(), training.end(), rng);
        for (const auto& p : training)
            net.train(p, 0.03);
    }

    int correct = 0;
    for (const auto& p : test)
        correct += (net.predict(p.x, p.y) >= 0.5) == p.label;

    std::cout << "Test accuracy: " << correct << "/" << test.size() << " ("
              << std::fixed << std::setprecision(1) << 100.0 * correct / test.size() << "%)\n\n";

    for (int row = 0; row < 24; ++row) {
        for (int col = 0; col < 76; ++col) {
            double prob = net.predict(-1.4 + col * 0.05, 1.4 - row * 0.1);
            std::cout << (prob < 0.4 ? '.' : prob > 0.6 ? '#' : '+');
        }
        std::cout << '\n';
    }
}
