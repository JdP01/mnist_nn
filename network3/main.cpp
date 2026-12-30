#include <iostream> 
#include <string>
#include <vector>
#include <random>
#include <fstream>
#include "components.hpp"

//instream data parser
std::vector<std::pair<Matrix, Matrix>> load_data(const std::string& img_path, const std::string& lbl_path) {
    std::ifstream img_file(img_path, std::ios::binary);
    std::ifstream lbl_file(lbl_path, std::ios::binary);

    std::vector<std::pair<Matrix, Matrix>> data;
    std::vector<float> pixels(784);
    unsigned char label;

    while (img_file.read(reinterpret_cast<char*>(pixels.data()), 784 * sizeof(float)) &&
           lbl_file.read(reinterpret_cast<char*>(&label), 1)) {

        // 1. Convert 784 floats into a 784x1 Matrix
        Matrix input(784, 1);
        for (int i = 0; i < 784; i++) {
            input.matrix[i] = static_cast<double>(pixels[i]);
        }

        // 2. Convert the single byte label into a 10x1 one-hot Matrix
        Matrix target(10, 1); // assumed zero-initialized
        target.matrix[label] = 1.0;

        data.push_back({input, target});
    }

    return data;
}


int main(){ 
    
    std::vector<std::pair<Matrix,Matrix>> training_data = load_data("../data/train_images.bin","../data/train_labels.bin");
    std::vector<std::pair<Matrix,Matrix>> test_data = load_data("../data/test_images.bin","../data/test_labels.bin");

    std::cout<<"training data loaded"<<std::endl;
    int epochs = 30;
    int batch_size = 10;
    double learning_rate = 0.2; //LR = 1.5 -> 97.29% accuracy
    double lambda = 10;
    Network net({784,100,10});  

    std::cout<<"Starting Training"<<std::endl;
    std::cout<<"-----------------"<<std::endl;
    std::cout<<"Number of Epochs: "<<epochs<<std::endl;
    std::cout<<"Batch Size: "<<batch_size<<std::endl;
    std::cout<<"Learning Rate: "<<learning_rate<<std::endl;
    std::cout<<"Lambda Reg: "<<lambda<<std::endl;



    //training_data has to be a vector {input_matrix (784), expected_answer_matrix(10)} 
    net.SGD(training_data, epochs, batch_size, learning_rate,lambda,test_data);

    return 0;
};