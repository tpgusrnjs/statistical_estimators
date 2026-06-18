#include "distributions/binomial.hpp"
#include "distributions/exponential.hpp"
#include "distributions/normal.hpp"
#include "distributions/poisson.hpp"
#include "optimization/gradient_descent.hpp"
#include "optimization/newton_raphson.hpp"

#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

std::vector<double> readData() {
    std::vector<double> data;
    double value = 0.0;

    while (std::cin >> value) {
        data.push_back(value);
    }

    if (data.empty()) {
        data = {2.1, 1.3, 0.8, 3.4, 1.9};
    }

    return data;
}

int main() {
    std::vector<double> expData = readData();
    std::vector<double> countData = {3, 4, 5, 4, 6};
    std::vector<double> normalData = {2.1, 1.9, 2.4, 2.0, 1.8};

    Exponential exponential;
    Poisson poisson;
    Binomial binomial(10);
    Normal normal;

    double sum = std::accumulate(expData.begin(), expData.end(), 0.0);
    double n = expData.size();

    GradientDescent gd;
    NewtonRaphson newton;

    GDResult gdResult = gd.maximize(
        1.0,
        [n, sum](double lambda) { return n / lambda - sum; },
        0.01
    );

    NewtonResult newtonResult = newton.maximize(
        1.0,
        [n, sum](double lambda) { return n / lambda - sum; },
        [n](double lambda) { return -n / (lambda * lambda); }
    );

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "Exponential lambda\n";
    std::cout << "MoM    : " << exponential.mom(expData)[0] << '\n';
    std::cout << "MLE    : " << exponential.mle(expData)[0] << '\n';
    std::cout << "GD     : " << gdResult.theta << '\n';
    std::cout << "Newton : " << newtonResult.theta << "\n\n";

    std::cout << "Poisson lambda\n";
    std::cout << "MoM    : " << poisson.mom(countData)[0] << '\n';
    std::cout << "MLE    : " << poisson.mle(countData)[0] << "\n\n";

    std::cout << "Binomial p (trials = 10)\n";
    std::cout << "MoM    : " << binomial.mom(countData)[0] << '\n';
    std::cout << "MLE    : " << binomial.mle(countData)[0] << "\n\n";

    std::cout << "Normal mu, sigma\n";
    std::cout << "MoM    : " << normal.mom(normalData)[0] << ", " << normal.mom(normalData)[1] << '\n';
    std::cout << "MLE    : " << normal.mle(normalData)[0] << ", " << normal.mle(normalData)[1] << '\n';

    return 0;
}
