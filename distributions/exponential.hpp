#pragma once

#include "distribution.hpp"

#include <cmath>
#include <numeric>
#include <vector>

class Exponential : public Distribution {
public:
    std::vector<double> mom(const std::vector<double>& data) const override {
        return mle(data);
    }

    std::vector<double> mle(const std::vector<double>& data) const override {
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return {data.size() / sum};
    }

    double logLikelihood(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double lambda = theta[0];
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return data.size() * std::log(lambda) - lambda * sum;
    }

    std::vector<double> score(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double lambda = theta[0];
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return {data.size() / lambda - sum};
    }

    std::vector<std::vector<double>> hessian(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double lambda = theta[0];
        return {{-data.size() / (lambda * lambda)}};
    }
};
