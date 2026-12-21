#include <iostream> 
#include <string>
#include <vector>
#include <random>
#include <cmath> 

#include "components.hpp"

//Generate Random numbers
double gen_random(std::mt19937 &gen){

    // 3. Define the inclusive range [1, 100]
    std::normal_distribution<double> dist{0,1.0};

    // 4. Generate and print the random number
    double random_num = dist(gen);

    return random_num;
};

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

        };

        //INIT WEIGHT VECTORS
        for(int i = 0; i < (num_layers - 1); i ++){
            
            int from = layers[i]; //get number of neurons in from layer
            int to = layers[i+1]; // get number of neurons in to layer

            Matrix from_to_weights(to,from); //initialize and store a matrix of size to*from
            from_to_weights.randomize_matrix(gen);
            weights.push_back(from_to_weights);
        };
        std::cout<<"finished network init"<<std::endl;

    };

void Network::print_biases_and_weights(){ 

        int bias_len = biases.size();
        int wts_len = weights.size();

            for(int i = 0; i < bias_len; i++){
            
            std::cout<<"layer number: "<<i+1<<std::endl;
            biases[i].print_matrix();

            std::cout<<std::endl<<std::endl;
        };

        for(int i = 0; i < wts_len; i++){
            
            std::cout<<"weights number: "<<i<<std::endl;

            weights[i].print_matrix();

            std::cout<<std::endl<<std::endl;
        };
}

std::vector<Matrix> Network::feedforward(Matrix input){ 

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
    };

    return a;
};

void Network::main_training_loop(){ 
    
}

Matrix sigmoid(Matrix input){ 

    int size = input.m * input.n;
    double e = std::exp(1.0);

    Matrix output(input.m,input.n); 
    
    for(int i = 0; i < size; i++){ 
        output.matrix[i] = 1/(1+std::exp(-input.matrix[i]));
    }

    return output;
};

Matrix::Matrix(int i,int j){
        
        m = i; 
        n = j;
        size = m*n;

        matrix.resize(m*n);
     
    };

void Matrix::randomize_matrix(std::mt19937 &gen){
    
        for(int i = 0; i < size; i++){ 
            double random = gen_random(gen);
            matrix[i] = random;
        };
        
};

Matrix Matrix::add_matrix(const Matrix &second_matrix){ 

    assert(m == second_matrix.m and n == second_matrix.n); //check matrices are same size
    
    Matrix output(m,n);

    for(int i = 0; i < m; i++){ //loop through both matrices and add each value together
        for(int j =0; j < n; j++){ 

            double sum = get_index(i,j) + second_matrix.get_index(i,j);

            output.set_index(i,j,sum); //insert sum to output matrix
        };
    };
    return output;
};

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

                    //std::cout<<i<<" "<<j<<" "<<k<<std::endl;
                };

                //add entry to new matrix in i'th row, k'th col
                product_matrix.set_index(i,k,sum);

                sum = 0;

            };
        };
        
        return product_matrix;
    };
        
void Matrix::set_index(int row, int col,double value){ 

    int index = row*n + col;
    matrix[index] = value;
};

double Matrix::get_index(int row,int col) const{ //given (i,j) returns value at that index

        int index = row*n + col; //rows by the length of one row + col for offset
        return matrix[index]; 
    };

void Matrix::print_matrix(){ 

        std::cout<<" [ ";
        for(int i = 0; i < size; i++){ 

            //if new row
            if((i != 0) and (i % n == 0)) { 
                std::cout<<" ] "<<std::endl<<" [ ";
            };

            std::cout<<matrix[i]<<" ,";
    
        };
        std::cout<<" ]";
    };
