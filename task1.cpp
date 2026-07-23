#include <iostream>
#include <vector>
using namespace std;


double predict(double x,double w,double b){
    return w*x+b;
}

double mseLoss(vector<double> &x,vector<double>&y,double w, double b){
    int n=x.size(); //number of samples
    double loss=0;
    for(int i=0;i<n;i++){
        double prediction=predict(x[i],w,b);
        loss+=(prediction-y[i])*(prediction-y[i]);
    }
    return loss/n; //mean square error
}

int main() {

    // Dataset (Hours Studied vs Marks)
    vector<double> x = {
        1,2,3,4,5,6,7,8,9,10,
        11,12,13,14,15,16,17,18,19,20
    }; //Hours

    vector<double> y = {
        3,5,7,9,11,13,15,17,19,21,
        23,25,27,29,31,33,35,37,39,41
    }; //marks

    // Weight and Bias Initialization
    double w = 0.0;
    double b = 0.0;

    //hyperparameters
    double learning_rate = 0.001;
    int epochs = 5000; //number of times our machine will see the dataset


    cout<<"Initial Weight = "<<w<<endl;
    cout<<"Initial Bias = "<<b<<endl;
    cout<<"Initial Loss = "<<mseLoss(x,y,w,b)<<endl;

    // Training loop
    int n=x.size();
    for(int epoch=0; epoch<epochs; epoch++)
    {
        double dw = 0; //grad reset
        double db = 0;

        //Gradient calc
        for(int i=0;i<n;i++)
        {
            double prediction = predict(x[i],w,b);
            double error = prediction-y[i];

            dw += (2.0/n) * error * x[i]; //weight kitna change karna h
            db += (2.0/n) * error; // derivative -ve mtlb badhega +ve mtlb ghatega
        }

        //gradient descent update
        w = w - learning_rate*dw;
        b = b - learning_rate*db;
    }

    //results
    cout<<"\nAfter Training\n";

    cout<<"Final Weight = "<<w<<endl;
    cout<<"Final Bias = "<<b<<endl;
    cout<<"Final Loss = "<<mseLoss(x,y,w,b)<<endl;

    cout<<"\nFinal Equation:\n";
    cout<<"y = "<<w<<" * x + "<<b<<endl;

    return 0;
}