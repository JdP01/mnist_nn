#include <iostream> 
#include <string>
#include <vector>
#include <random>
#include "components.hpp"


int main(){ 
    
    //Matrix big(10,5);
    //big.print_matrix();

    //std::vector<int> input = {3,4,3};
    //Network brain(input);
//
    //brain.print_biases_and_weights();


    return 0;
};


/* TEST DOT PRODUCT FUNCTION

 std::random_device rd;
    std::mt19937 gen(rd());


    Matrix first(3,2);
    Matrix second(2,3);

    first.randomize_matrix(gen);
    second.randomize_matrix(gen);

    Matrix product = first.dot_product(second);

    std::cout<<"first matrix: "<<std::endl;
    first.print_matrix();

    std::cout<<std::endl<<"second matrix: "<<std::endl;
    second.print_matrix();

    std::cout<<std::endl<<"product matrix: "<<std::endl;
    product.print_matrix();
    */