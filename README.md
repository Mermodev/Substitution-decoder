## Description
This is a tool used to both decrypt and encrypt message with any substitution cipher that is implemented. 
To decrypt wihout knowing the correct cipher it uses a neural network designed to recognize polish words and displays the certainty of given cipher being used.
All cipher codes are stored in separate directory and can be used outside of the tool (after being compiled)

## Usage
> The tool only suports polish words.
To use the tool simply use `` ./main `` and it will show you the help menu.
The flags that are accepted for the code are as follows:
If you want the file to run certain neural network the -m flag must be specified.
Currently only the default option for activation function (sigmoid) works.

## Instalation 
To install simply run : 
```
git clone https://github.com/Mermodev/Substitution-decoder.git 
cd Substitution-decoder/
g++ main.cpp -o main -O3
```

