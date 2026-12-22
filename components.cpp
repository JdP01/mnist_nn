#include <iostream> 
#include <string>
#include <vector>
#include <random>
#include <cmath> 
#include <utility>

#include "components.hpp"

//Generate Random numbers
double gen_random(std::mt19937 &gen){

    // 3. Define the inclusive range [1, 100]
    std::normal_distribution<double> dist{0,1.0};

    // 4. Generate and print the random number
    double random_num = dist(gen);

    return random_num;
}

//Constructor for Network initializes biases and weights matrices to random matrices
Network::Network(std::vector<int> input): layers(input){ 

        num_layers = layers.size();

        //seed for random number generation
        std::random_device rd;
        std::mt19937 gen(rd());

        //INIT BIASES VECTORS
        for(int i = 1; i < num_layers; i ++){   //init i to 1 to skip input layer (no bias)
            
            int neurons = layers[i]; //get number of neurons for each layer
            Matrix ith_bias(neurons,1); //initialize and store a matrix of size i * 1
            ith_bias.randomize_matrix(gen);
            biases.push_back(ith_bias);

        }

        //INIT WEIGHT VECTORS
        for(int i = 0; i < (num_layers - 1); i ++){
            
            int from = layers[i]; //get number of neurons in from layer
            int to = layers[i+1]; // get number of neurons in to layer

            Matrix from_to_weights(to,from); //initialize and store a matrix of size to*from
            from_to_weights.randomize_matrix(gen);
            weights.push_back(from_to_weights);
        }

        std::cout<<"finished network init"<<std::endl;

    }

void Network::print_biases_and_weights(){ 

        int bias_len = biases.size();
        int wts_len = weights.size();

            for(int i = 0; i < bias_len; i++){
            
            std::cout<<"layer number: "<<i+1<<std::endl;
            biases[i].print_matrix();

            std::cout<<std::endl<<std::endl;
        }

        for(int i = 0; i < wts_len; i++){
            
            std::cout<<"weights number: "<<i<<std::endl;

            weights[i].print_matrix();

            std::cout<<std::endl<<std::endl;
        }
}

//-----------------------------
//Main Functions For Learning
//-----------------------------

//Feedforward function
std::pair<std::vector<Matrix>, std::vector<Matrix>> Network::feedforward(Matrix input){ 

    std::vector<Matrix> z;
    std::vector<Matrix> a;

    Matrix z_i(0,0);

    Matrix prev = input;

    a.push_back(input);

    for(int i = 0; i < num_layers; i++){ //for every layer

        //need to sum matrices, need to figure out new size for matrix every loop
        
        z_i = (weights[i].dot_product(prev));
        z.push_back(z_i.add_matrix(biases[i]));

        a.push_back(sigmoid(z[i]));

        prev = a[i+1];
    }

    return {a,z};
}

//backpropagation
void Network::backpropagation(Matrix input, Matrix y){ 

    //feedforward should return (z,a)
    auto [a,z] = feedforward(input);
    //backprop here

    //compute final error 
    std::vector<Matrix> error_delta(num_layers-1);

    //compute partial derivative \partial C / \partial a which can be found with (a - y)
    Matrix nabla_a_c = a.back().subtract_matrix(y);
    Matrix sig_prime_z = sigmoid_prime(a.back());// compute sigmoid prime
    
    Matrix final_layer_error = nabla_a_c.hadamard_product(sig_prime_z); //full function for error 

    error_delta.back() = final_layer_error;

    //for loop going backwards in layers until first hidden layer 
    //start at -3 to account for 0 index and avoid separately computed final layer error, 
    for(int i = num_layers-2; i > 0; i--){    
        
        error_delta[i-1] = transpose(weights[i]).dot_product(error_delta[i]).hadamard_product(sigmoid_prime(a[i]));
    }

    //here we do stochastic gradient descent
    
}

//Stochastic Gradient Descent
//excluding test_data input for now, can add later 
void Network::SGD(std::vector<std::pair<Matrix, Matrix>> training_data, int epochs, int batch_size,double learning_rate){ 

    //epoch = number of times we go through all data

    //split our data into x batches each of a specific batch_size

    /*for i in epochs
            
        shuffle data

        list batches = data evenly split into batches 

        for batch in batches //for every batch in our list of batches

            for k in batch //for every individual sample k in our batch 

                run backprop for sample k

            update_weights using list of errors in batch
    */

    for(int i = 0; i < epochs; i++){ 

        std::vector<std::pair<Matrix,Matrix>> suffled_data = shuffle(training_data);

        //memory inefficient, dont have to actually allocate all of this I can just simulate it in a loop
        std::vector<std::vector<std::pair<Matrix,Matrix>>> batches = split(shuffled_data);
        

        
        for(int j = 0; j < batches[i].size(); j++){ //loop over all batches of data 
            
            for(int k = 0; k < batches[i][j]; k++){ 

            }

        }
    }
}

void update_weights_biases(){ 

}

std::vector<std::pair<Matrix,Matrix>> shuffle(std::vector<std::pair<Matrix,Matrix>> training_data){ 


}

//-----------------------------
//helper functions 
//-----------------------------
Matrix sigmoid(Matrix input){ 

    int size = input.m * input.n;
    double e = std::exp(1.0);

    Matrix output(input.m,input.n); 
    
    for(int i = 0; i < size; i++){ 
        output.matrix[i] = 1/(1+std::exp(-input.matrix[i]));
    }

    return output;
}
Matrix sigmoid_prime(Matrix a){ //function expects a to already be sigmoid(z)

    Matrix one_matrix(a.m,a.n);
    int len = a.m * a.n;
    for(int i =0; i < len; i ++){ //populate matrix with ones
        one_matrix.matrix[i] = 1;
    }

    return a.hadamard_product(one_matrix.subtract_matrix(a));
}
Matrix transpose(Matrix a){ 

    Matrix out(a.n,a.m); //swap height and width 

    for(int i =0; i < a.n; i++){ 
        for (int j =0; j < a.m; j ++){ 
            
            out.set_index(i,j,a.get_index(j,i)); //swap values 

        }
    }
    return out;
}

//-----------------------------
//matrix constructor 
//-----------------------------
Matrix::Matrix(int i,int j){
        
        m = i; 
        n = j;
        size = m*n;

        matrix.resize(m*n);
     
    }

//-----------------------------
//matrix helper functions
//-----------------------------
void Matrix::randomize_matrix(std::mt19937 &gen){
    
        for(int i = 0; i < size; i++){ 
            double random = gen_random(gen);
            matrix[i] = random;
        }
        
}
Matrix Matrix::add_matrix(const Matrix &second_matrix){ 

    assert(m == second_matrix.m and n == second_matrix.n); //check matrices are same size
    
    Matrix output(m,n);

    for(int i = 0; i < m; i++){ //loop through both matrices and add each value together
        for(int j =0; j < n; j++){ 

            double sum = get_index(i,j) + second_matrix.get_index(i,j);

            output.set_index(i,j,sum); //insert sum to output matrix
        }
    }
    return output;
}
Matrix Matrix::subtract_matrix(const Matrix &second_matrix){ 

    assert(m == second_matrix.m and n == second_matrix.n); //check matrices are same size
    
    Matrix output(m,n);

    for(int i = 0; i < m; i++){ //loop through both matrices and add each value together
        for(int j =0; j < n; j++){ 

            double sum = get_index(i,j) - second_matrix.get_index(i,j);

            output.set_index(i,j,sum); //insert sum to output matrix
        }
    }
    return output;
}
Matrix Matrix::hadamard_product(const Matrix &second_matrix){ 

    assert(m == second_matrix.m and n == second_matrix.n); //check matrices are same size
    
    Matrix output(m,n);

    for(int i = 0; i < m; i++){ //loop through both matrices and add each value together
        for(int j =0; j < n; j++){ 

            double sum = get_index(i,j) * second_matrix.get_index(i,j);

            output.set_index(i,j,sum); //insert sum to output matrix
        }
    }
    return output;
}
Matrix Matrix::dot_product(const Matrix &second_matrix){ 

        assert(n == second_matrix.m); //ensure valid matrix size

        Matrix product_matrix(m,second_matrix.n); //matrix with m rows and second_matrix.n cols

        double first_val;
        double second_val;
        double product;
        double sum = 0;

        for(int i =0; i < m; i++){ //go first matrix rows

            for(int k =0; k < second_matrix.n; k ++){ //go over second_matrix cols
                
                for(int j =0; j < n; j++){ //go over first matrix cols/second_matrix rows

                    first_val = get_index(i,j);
                    second_val = second_matrix.get_index(j,k);
                    
                    product = first_val*second_val;
                    sum += product;

                }

                //add entry to new matrix in i'th row, k'th col
                product_matrix.set_index(i,k,sum);

                sum = 0;

            }
        }
        
        return product_matrix;
    }
void Matrix::set_index(int row, int col,double value){ 

    int index = row*n + col;
    matrix[index] = value;
}
double Matrix::get_index(int row,int col) const{ //given (i,j) returns value at that index

        int index = row*n + col; //rows by the length of one row + col for offset
        return matrix[index]; 
    }
void Matrix::print_matrix(){ 

        std::cout<<" [ ";
        for(int i = 0; i < size; i++){ 

            //if new row
            if((i != 0) and (i % n == 0)) { 
                std::cout<<" ] "<<std::endl<<" [ ";
            }

            std::cout<<matrix[i]<<" ,";
    
        }
        std::cout<<" ]";
    }
