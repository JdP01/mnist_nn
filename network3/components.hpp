#include <iostream> 
#include <string>
#include <vector>
#include <random>
#include <cassert>

#pragma once

struct Matrix{ 

    std::vector<double> matrix;

    int m = 0;
    int n = 0; 
    int size = 0;

    //default constructor
    Matrix() = default;

    //Constructor given a number of rows and cols we initialize it with random numbers
    Matrix(int i,int j);

    void randomize_matrix(std::mt19937 &gen);

    Matrix dot_product(const Matrix &second_matrix);
    Matrix add_matrix(const Matrix &second_matrix);
    Matrix subtract_matrix(const Matrix &second_matrix);
    Matrix hadamard_product(const Matrix &second_matrix);


    void set_index(int m, int n,double value);
    double get_index(int row,int col) const;

    void print_matrix();
    

};

struct Network { 

    std::vector<int> layers; //sizes is a list containing the number of neurons in each layer for n layers [200,30,5] would be a 3 layers

    int num_layers;

    std::vector<Matrix> biases; //n * 1 matrix where we store bias
    std::vector<Matrix> weights; //m * n matrix where columns is the from nodes and rows are the to nodes

    //Constructor for network initializes biases and weights matrices to random matrices

    Network(std::vector<int> size);

    std::pair<std::vector<Matrix>, std::vector<Matrix>> feedforward(Matrix& input);

    std::pair<std::vector<Matrix>, std::vector<Matrix>> backpropagation(Matrix& input, Matrix& y);

    void SGD(std::vector<std::pair<Matrix, Matrix>>& training_data, int epochs, int batch_size,double learning_rate,double lambda,std::vector<std::pair<Matrix, Matrix>>& test_data);

    void update_weights_biases(double learning_rate,double lambda, int batch_size,int data_size, std::vector<Matrix>& nabla_b,std::vector<Matrix>& nabla_w);

    double evaluate(std::vector<std::pair<Matrix,Matrix>>& data);

    void print_biases_and_weights();



};
