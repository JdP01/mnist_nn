#include <iostream> 
#include <string>
#include <vector>
#include <random>
#include "components.hpp"


int main(){ 
    
    
    int epochs = 30;
    int batch_size = 10000;
    int learning_rate = 0.01;

    Network net({20,30,20});
    net.SGD(training_data, epochs, batch_size, learning_rate);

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