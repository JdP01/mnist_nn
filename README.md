# Digit Recognition Neural Network 

I started this project working alongside Michael Nielsen's Book *Neural Networks and Deep Learning* as part of a 10 part curriculum to ML, deep learning, and AI. 

Most of the underlying inspiration, structure, and heuristics for hyperparameters were pulled from his book. I took this on purely as a learning experience. Because of that, I have implemented all of the code myself, using the textbook with some AI tutoring and explanations to derive the math on paper before implementation.

This project uses no advanced linear algebra or Deep Learning libraries and essentially everything is implemented from scratch (as you might notice with my $O(n^3)$ matrix multiplication function)

## Network 1 

- Network 1 implemented a baseline feedforward Neural Network trained with backpropagation, stochastic gradient descent (SGD) and mean squared error (MSE) with no additional optimization or regularization, later implementing a simple learning rate decay schedule.
- All values were initialized with a Gaussian distribution with mean 0, std 1.
---
    - Number of Epochs: 30
    - Batch Size: 10
    - Learning Rate: 3
    - Network structure: {784,30,10}

    - Max Test Accuracy achieved: 95.28% 

## Network 2

- The quadratic cost function's derivation for our final layer error gives us the terms $\delta_j^L = \frac{\partial C}{\partial a_j^L} \sigma'(z_j^L)$. The main issue with this function is the inclusion of the sigmoid derivative. Our final layer's weighted input can easily reach an extreme value that pushes $\sigma '$ close to 0, effectively saturating our neuron early on, drastically slowing down any learning. 

- Network 2 was a small change from Network 1, swapping out our quadratic cost function for our cross-entropy cost function. The cross-entropy cost function allowed the network to drop the sigmoid derivative from the output error term, preventing saturated neurons in the final layer from slowing down learning early in training.

- I found that increasing the number of neurons in layer 2 to 100 with the cross-entropy cost function greatly increased accuracy. However, continuing to increase the number of neurons gave diminishing returns and increased training time. 

- Experimenting with learning rate, I initially got a test accuracy $\approx$ 96.85% with LR = 3. Going below LR = 1, training progress slowed down and was more susceptible to getting caught in flat areas which would require more training epochs to escape.
---
    - Number of Epochs: 30
    - Batch Size: 10
    - Learning Rate: 1.5
    - Network structure: {784,100,10}

    - Max Test Accuracy achieved: 97.29% 

## Network 3

- In this network I implemented everything else I thought of within reason to attempt test accuracy maximization.

- A large problem I discovered while experimenting and trying to further understand the error gradient for hidden neurons was that our hidden layer error $\delta^l = ((w^{l+1})^T \delta^{l+1}) \odot \sigma'(z^l)$ was still being scaled by the sigmoid derivative. After spending some time thinking about this, I realized that similarly to our earlier problem with saturated final layer neurons, hidden neurons had this issue. In a conversation with ChatGPT I pointed this out, and it turns out it has a name, *the vanishing gradient problem*, and one way to mitigate it is ReLU.

- ReLU essentially replaces our hidden layer sigmoid activation with a piecewise linear function. As opposed to the sigmoid function, this one grows indefinitely in the positive space, while hitting 0 when $x \leq 0$. The main benefit of these neurons, is that ReLU has no flat spots in the positive space, therefore its derivative can't scale down our gradient to an ineffective magnitude.

- Given ReLU's unbounded positive growth, I implemented a softmax function for the output of our final layer, normalizing everything to a probability distribution across our output layer where the sum of all neurons = 1.

- Some issues I ran into implementing ReLU neurons with softmax had to do with unbounded positive growth and dying neurons. 

1. **Leaky ReLU**: An issue with the ReLU neuron is the fact that for any negative input, we set our activation to 0, this causes what is known as dying neurons where their value remains at 0 for the remainder of the training and renders it useless. To avoid this issue we implement Leaky ReLU, a simple mitigation technique where for any negative inputs, we instead evaluate the activation to $0.01\times z$ where z is our weighted input, this is a simple but proven way to mitigate dead neurons.  

2. **Numerical Overflow in Softmax**: The softmax function requires taking exponentials of the input values. During my first run with softmax I found any weighted input over 709 would overflow to infinity given that $e^{709.78} = 1.79... \times 10^{308}$ is the maximum number a double-precision fp number can store. To fix this, before calculating $e^{z_i}$ I subtracted the maximum value in our entire weighted input matrix from every value, adjusting everything down to a manageable value.

3. **Exploding Gradients and Activations in ReLU**: The original initialization technique for my weights (Gaussian, mean = 0, std = 1) caused activation magnitudes to blow up across layers. To fix this I implemented He intialization which brought down our standard deviation in our Gaussian init to $std = \sqrt{2/n_{in}}$ greatly reducing the size of our weights. 

For my first run after implementing these, I started evaluating on our training set (something I should've done from the start) and found I was overfitting the model quite a bit.

--- 
    - Max Training Accuracy Achieved: 100% 
    - Max Test Accuracy Achieved: 97.65%

-  yes, we literally achieved 100% accuracy on our training data while barely improving our test accuracy compared to Network 2. Needless to say, the network is overfitting.

4. **L2 Regularization**: To address overfitting I implemented L2 Regularization. This essentially weighs our cost function by the sum of the square of all weights in our network. The purpose of adding this is to make adding higher weighted edges expensive. 

- It might seem like this is addressing something else, however the explanation for this is quite satisfying. If we think of an overfitted network, we can think of it as being strongly trained to predict on its training data, meaning the pathways for the training data are strongly engrained in it. By forcing small weights, we force the network to more broadly generalize good and bad decisions, making it focus more specifically on generalized classification over very specific details in our trianing data.

- after implementing L2 Regularization, our accuracy jumped up hitting a new max.

---
    - Number of Epochs: 50
    - Batch Size: 10
    - Learning Rate: 0.2
    - Network Layer Structure: {784,100,10}
    - Lambda: 10

    - Max Test Accuracy achieved: 98.33% 




### Running it
Running it is very simple, your working directory should be one of the network directories, from there: 

**For debugging**:  g++ -g main.cpp components.cpp -o main

**To run fully optimized**: g++ -O3 main.cpp components.cpp -o main

