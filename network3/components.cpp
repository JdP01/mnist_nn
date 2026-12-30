#include <iostream> 
#include <string>
#include <vector>
#include <random>
#include <cmath> 
#include <utility>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>

#include "components.hpp"

Matrix leaky_relu(Matrix &input);
Matrix leaky_relu_prime(Matrix &z);
Matrix softmax(Matrix &input);

Matrix transpose(Matrix &a);
void shuffle(std::vector<std::pair<Matrix,Matrix>>& data);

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
            
            std::normal_distribution<double> dist{0.0, std::sqrt(2.0 / from)};
            
            for(int k = 0; k < from_to_weights.size; k++){
                from_to_weights.matrix[k] = dist(gen);
            }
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
std::pair<std::vector<Matrix>, std::vector<Matrix>> Network::feedforward(Matrix& input){ 

    std::vector<Matrix> z;
    std::vector<Matrix> a;

    Matrix prev = input;


    a.push_back(input);

    for(int i = 0; i < num_layers-1; i++){ //for every layer

        //need to sum matrices, need to figure out new size for matrix every loop
        
        z.push_back((weights[i].dot_product(prev)).add_matrix(biases[i]));

        if (i < num_layers-2){
            a.push_back(leaky_relu(z[i]));
        }
        else{ 
            a.push_back(softmax(z[i]));
        }
        //since a has input in index 0, it is shifted forward by 1 compared to z
        prev = a[i+1];
    }

    return {a,z};
}

//backpropagation
std::pair<std::vector<Matrix>, std::vector<Matrix>> Network::backpropagation(Matrix& input, Matrix& y){ 

    //feedforward returns our activation and weighted input matrices
    auto [a,z] = feedforward(input);
    //backprop here

    //vector of matrices holding errors for every layer (excluding input) 
    std::vector<Matrix> error_delta(num_layers-1);

    //compute Cross Entropy error (a - y)
    // notice our cross entropy error gets rid of our need for sigmoid_prime which can saturate neurons at extreme values
    Matrix final_error = a.back().subtract_matrix(y); 

    error_delta.back() = final_error;

    std::vector<Matrix> nabla_w(num_layers-1); 

    //for loop going backwards in layers until first hidden layer 
    //start at -2 to account for 0 index and avoid separately computed final layer error, 
    for(int i = num_layers-2; i > 0; i--){    
        
        error_delta[i-1] = transpose(weights[i]).dot_product(error_delta[i]).hadamard_product(leaky_relu_prime(z[i-1]));
        nabla_w[i] = error_delta[i].dot_product(transpose(a[i]));
    }

    nabla_w[0] = error_delta[0].dot_product(transpose(a[0]));

    return {error_delta,nabla_w};
}

//Stochastic Gradient Descent
//excluding test_data input for now, can add later 
void Network::SGD(std::vector<std::pair<Matrix, Matrix>>& training_data, int epochs, int batch_size,double learning_rate,double lambda,std::vector<std::pair<Matrix, Matrix>>& test_data){ 

    /*for i in epochs
        shuffle data
        list batches = data evenly split into batches 
        for batch in batches //for every batch in our list of batches
            for k in batch //for every individual sample k in our batch 
                run backprop for sample k
            update_weights using list of errors in batch
    */

    int data_size = training_data.size();

    for(int i = 0; i < epochs; i++){ 

        
        //if(i == (epochs/2) or i == ((3*epochs)/4)){
        //     learning_rate = learning_rate/2;
        //     std::cout<<"learning rate is now: "<<learning_rate<<std::endl;
        //    }
        //start clock
        auto start = std::chrono::steady_clock::now();
        
        shuffle(training_data);

        //initialize prevs and skip loop 0
        auto[nabla_b,nabla_w] = backpropagation(training_data[0].first,training_data[0].second);
        std::vector<Matrix> prev_nabla_b = nabla_b;
        std::vector<Matrix> prev_nabla_w = nabla_w;

        if( i == epochs/5 or i ==(epochs*2)/5 or i == (epochs*3)/5 or i == (epochs*4)){ 

            learning_rate = learning_rate/2.0;
            std::cout<<" learning rate updated"<<std::endl;

        }
        
        for(int j = 1; j < data_size; j++){ //loop over all batches of data 
            
            if ((j) % batch_size == 0) { //every synthetic batch we finish we update the weights
                //update weights
                update_weights_biases(learning_rate,lambda,batch_size,data_size,prev_nabla_b,prev_nabla_w);
            }
            auto[nabla_b,nabla_w] = backpropagation(training_data[j].first,training_data[j].second);
            
            //loops below sum all matrices of errors for each corresponding layer  
            for(int k = 0; k < nabla_b.size(); k++){ 
                prev_nabla_b[k] = prev_nabla_b[k].add_matrix(nabla_b[k]);
            }
            for(int k = 0; k < nabla_w.size(); k++){ 
                prev_nabla_w[k] = prev_nabla_w[k].add_matrix(nabla_w[k]);
            }
        }
        int remaining = data_size % batch_size;  //flush rest of the remaining batch
        if (remaining == 0) remaining = batch_size; 
        update_weights_biases(learning_rate,lambda,remaining,data_size,prev_nabla_b,prev_nabla_w);

          // Code to measure (e.g., sleeping for 1.5 seconds)
        
        //Time keeping
        auto end = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = end - start;

        std::cout<<" epoch "<<i<<" finished in "<<elapsed.count()<<" seconds"<<std::endl;
        
        double test_accuracy = evaluate(test_data);
        double training_accuracy = evaluate(training_data);

        std::cout<<"Training accuracy was: "<<training_accuracy<<std::endl;
        std::cout<<"Test accuracy was: "<<test_accuracy<<std::endl;
    }
}

void Network::update_weights_biases(double learning_rate,double lambda, int batch_size,int data_size, std::vector<Matrix>& nabla_b,std::vector<Matrix>& nabla_w){ 

    //find average error for biases
    for(int i = 0; i < nabla_b.size(); i ++){ //for every matrix in our nabla_b
        int size = nabla_b[i].size;
        for(int j = 0; j < size; j++){ //for every value in every matrix, replace it with average
            biases[i].matrix[j] -= (learning_rate / batch_size) * nabla_b[i].matrix[j];
            nabla_b[i].matrix[j] = 0; //update matrix for next loop
        }
    }
    //find average error for weights
    for(int i = 0; i < nabla_w.size(); i ++){ //for every matrix in our nabla_b
        int size = nabla_w[i].size;
        for(int j = 0; j < size; j++){ //for every value in every matrix, replace it with average

            //updated to implement L2 regularization
            weights[i].matrix[j] =(weights[i].matrix[j] - ((learning_rate / batch_size) * nabla_w[i].matrix[j]) - (((learning_rate*lambda)/data_size) * weights[i].matrix[j]));
            nabla_w[i].matrix[j] = 0;
        }
    }
}

int argmax(const Matrix& m) {

    //returns the largest value in a matrix
    int max_idx = 0;
    double max_val = m.matrix[0];
    for (int i = 1; i < m.size; i++) {
        if (m.matrix[i] > max_val) {
            max_val = m.matrix[i];
            max_idx = i;
        }
    }
    return max_idx;
}

double Network::evaluate(std::vector<std::pair<Matrix,Matrix>>& data){ 

    int size = data.size();
    double score = 0;

    for(int i =0; i < size; i++){ 

        auto[a,z] = feedforward(data[i].first);

        
        int model_guess = argmax(a.back());
        int right_ans = argmax(data[i].second); 
        
        if(model_guess == right_ans){   //compare our response to the largets value value
            score ++; 
        }
    } 
    
    double final_score = score/size;

    return final_score;
}

void shuffle(std::vector<std::pair<Matrix,Matrix>>& data){ 

    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(data.begin(), data.end(), g);

}


//-----------------------------
//helper functions 
//-----------------------------
Matrix leaky_relu(Matrix &input){ 

    int size = input.m * input.n;
    Matrix output = input; 
    
    for(int i = 0; i < size; i++){ 
        
        if (input.matrix[i] <= 0){
            output.matrix[i] = 0.01 * input.matrix[i];
        }
        //else it just stays the same
    }

    return output;
}
Matrix leaky_relu_prime(Matrix &z){ 

    int size = z.m * z.n;
    Matrix output(z.m,z.n); 

    for(int i = 0; i < size; i++){ 
        
        if (z.matrix[i] > 0){ 

            output.matrix[i] = 1; 
        }
        else{
            output.matrix[i] = 0.01;
        }
    }

    return output;
}
Matrix softmax(Matrix &input){ 

    int size = input.m * input.n;
    Matrix output = input; 
    double max = input.matrix[argmax(input)];
    //softmax(z) = e^z_i / sum e^z_j
    //where i is our current neuron and j iterates over all neurons in the final layer
    for(int i = 0; i < size; i++){ 
        
        double z_i = input.matrix[i]- max;

        double denom_sum = 0.0;

        for (int j =0; j < size; j++){
                  
            double z_j = input.matrix[j] - max;
            
            denom_sum += std::exp(z_j);

        }

        output.matrix[i] = std::exp(z_i)/denom_sum;
    } 
    return output;
}

Matrix transpose(Matrix &a){ 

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

            double diff = get_index(i,j) - second_matrix.get_index(i,j);

            output.set_index(i,j,diff); //insert sum to output matrix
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
