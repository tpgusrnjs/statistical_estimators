#pragma once

#include "distribution.hpp"

#include <cmath>
#include <numeric>
#include <vector>

class Normal : public Distribution {
public:
    std::vector<double> mom(const std::vector<double>& data) const override {
        return mle(data);
    }

    std::vector<double> mle(const std::vector<double>& data) const override {
        double mu = mean(data);
        double var = 0.0;

        for (double x : data) {
            var += (x - mu) * (x - mu);
        }

        return {mu, std::sqrt(var / data.size())};
    }

    double logLikelihood(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double mu = theta[0];
        double sigma = theta[1];
        double ss = 0.0;

        for (double x : data) {
            ss += (x - mu) * (x - mu);
        }

        double n = data.size();
        double pi = 3.141592653589793;
        return -0.5 * n * std::log(2.0 * pi * sigma * sigma) - ss / (2.0 * sigma * sigma);
    }

    std::vector<double> score(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double mu = theta[0];
        double sigma = theta[1];
        double sumDiff = 0.0;
        double ss = 0.0;
        
        for (double x : data) {
            sumDiff += x - mu;
            ss += (x - mu) * (x - mu);
        }

        return {sumDiff / (sigma * sigma), -data.size() / sigma + ss / (sigma * sigma * sigma)};
    }

    std::vector<std::vector<double>> hessian(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double mu = theta[0];
        double sigma = theta[1];
        double sumDiff = 0.0;
        double ss = 0.0;

        for (double x : data) {
            sumDiff += x - mu;
            ss += (x - mu) * (x - mu);
        }

        double h11 = -data.size() / (sigma * sigma);
        double h12 = -2.0 * sumDiff / (sigma * sigma * sigma);
        double h22 = data.size() / (sigma * sigma) - 3.0 * ss / std::pow(sigma, 4);
        return {{h11, h12}, {h12, h22}};
    }

private:
    double mean(const std::vector<double>& data) const {
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return sum / data.size();
    }
};
