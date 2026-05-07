#pragma once
#include <bits/stdc++.h>
using namespace std;

class NeuralNetwork {
  public:
    int InputLayerSize, OutputLayerSize, HiddenLayerAmount;
    vector<int> HiddenLayerSizes;
    vector<vector<double>> NodeBiasValues;
    vector<vector<vector<double>>> EdgeValues;
    string ActivationFunctionName;
    int G;
    int AlphabetSize;

    vector<char32_t> Alphabet = {
      U'a', U'ą', U'b', U'c', U'ć', U'd', U'e', U'ę', U'f', U'g', U'h',
      U'i', U'j', U'k', U'l', U'ł', U'm', U'n', U'ń', U'o', U'ó', U'p',
      U'r', U's', U'ś', U't', U'u', U'w', U'y', U'z', U'ź', U'ż'
    };

    unordered_map<char32_t,int> AlphabetMap;

    NeuralNetwork(string ModelStructurePath) {
      AlphabetSize = Alphabet.size();
      for (int i = 0; i < AlphabetSize; i++)
        AlphabetMap[Alphabet[i]] = i;

      ifstream in(ModelStructurePath);
      if (!in) throw runtime_error("Cannot open model file");

      in >> G;
      InputLayerSize = pow(AlphabetSize, G);

      in >> ActivationFunctionName;

      in >> HiddenLayerAmount;
      HiddenLayerSizes.resize(HiddenLayerAmount);
      for (int i = 0; i < HiddenLayerAmount; i++)
        in >> HiddenLayerSizes[i];

      OutputLayerSize = 1;

      allocate_structure();
      load_biases(in);
      load_weights(in);
    }

    double Activation_function(double x) {
      if (ActivationFunctionName == "relu") return max(0.0, x);
      if (ActivationFunctionName == "sigmoid") return 1.0 / (1.0 + exp(-x));
      if (ActivationFunctionName == "tanh") return tanh(x);
      return x;
    }

    double Activation_derivative(double x) {
      if (ActivationFunctionName == "sigmoid") {
        double sig = 1.0 / (1.0 + exp(-x));
        return sig * (1.0 - sig);
      }
      if (ActivationFunctionName == "tanh") {
        double t = tanh(x);
        return 1.0 - t * t;
      }
      if (ActivationFunctionName == "relu") return x > 0 ? 1.0 : 0.0;
      return 1.0;
    }

    double Calculate(const string &Word) {
      vector<double> layer = WordToInputVector(Word);
      for (int L = 0; L < HiddenLayerAmount + 1; L++)
        layer = ActivateLayer(layer, L);
      return layer[0];
    }

    void Train(const string &Word, double Target, double LearningRate) {
      vector<double> layer = WordToInputVector(Word);
      vector<vector<double>> activations;
      vector<vector<double>> weightedSums;
      
      activations.push_back(layer);
      
      for (int L = 0; L < HiddenLayerAmount + 1; L++) {
        vector<double> weightedSum(NodeBiasValues[L].size());
        vector<double> output(NodeBiasValues[L].size());
        
        for (int j = 0; j < NodeBiasValues[L].size(); j++) {
          double sum = NodeBiasValues[L][j];
          for (int i = 0; i < EdgeValues[L].size(); i++)
            sum += activations.back()[i] * EdgeValues[L][i][j];
          weightedSum[j] = sum;
          output[j] = Activation_function(sum);
        }
        
        weightedSums.push_back(weightedSum);
        activations.push_back(output);
      }
      
      double output = activations.back()[0];
      
      vector<vector<double>> deltas(HiddenLayerAmount + 1);
      double outputDelta = (output - Target) * Activation_derivative(weightedSums.back()[0]);
      deltas[HiddenLayerAmount] = {outputDelta};
      for (int L = HiddenLayerAmount - 1; L >= 0; L--) {
        int currentSize = HiddenLayerSizes[L];
        deltas[L].resize(currentSize, 0.0);
        
        for (int j = 0; j < currentSize; j++) {
          double error = 0.0;
          for (int k = 0; k < deltas[L + 1].size(); k++) {
            error += deltas[L + 1][k] * EdgeValues[L + 1][j][k];
          }
          deltas[L][j] = error * Activation_derivative(weightedSums[L][j]);
        }
      }
      
      int last = HiddenLayerAmount;
      for (int i = 0; i < EdgeValues[last].size(); i++) {
        EdgeValues[last][i][0] -= LearningRate * deltas[last][0] * activations[last][i];
      }
      NodeBiasValues[last][0] -= LearningRate * deltas[last][0];
      
      for (int L = HiddenLayerAmount - 1; L >= 0; L--) {
        for (int i = 0; i < EdgeValues[L].size(); i++) {
          for (int j = 0; j < EdgeValues[L][i].size(); j++) {
            EdgeValues[L][i][j] -= LearningRate * deltas[L][j] * activations[L][i];
          }
        }
        for (int j = 0; j < NodeBiasValues[L].size(); j++) {
          NodeBiasValues[L][j] -= LearningRate * deltas[L][j];
        }
      }
    }

    void SaveModel(const string &ModelPath) {
      ofstream out(ModelPath);
      if (!out) throw runtime_error("Cannot save model file");
      
      out << G << "\n";
      out << ActivationFunctionName << "\n";
      out << HiddenLayerAmount << "\n";
      for (int size : HiddenLayerSizes)
        out << size << "\n";
      
      for (auto &layer : NodeBiasValues)
        for (auto &bias : layer)
          out << bias << "\n";
      
      for (auto &layer : EdgeValues)
        for (auto &from : layer)
          for (auto &w : from)
            out << w << "\n";
    }

  private:
    string ToLowerUTF8(const string &s) {
      string out;
      for (int i = 0; i < s.size(); ) {
        unsigned char c = s[i];

        if (c < 128) {
          if (c == ' ' ||
              (c >= '0' && c <= '9') ||
              (c >= 'a' && c <= 'z') ||
              (c >= 'A' && c <= 'Z')) 
          {
            out.push_back(tolower(c));
          }
          i++;
        } else {
          int len = 1;
          if ((c >> 5) == 0x6) len = 2;
          else if ((c >> 4) == 0xE) len = 3;
          else if ((c >> 3) == 0x1E) len = 4;

          for (int k = 0; k < len; k++)
            out.push_back(s[i + k]);

          i += len;
        }
      }
      return out;
    }

    char32_t NextUTF8(const string &s, int &i) {
      unsigned char c = s[i];
      if (c < 128) return s[i++];
      if ((c >> 5) == 0x6) {
        char32_t r = ((c & 0x1F) << 6) | (s[i+1] & 0x3F);
        i += 2;
        return r;
      }
      if ((c >> 4) == 0xE) {
        char32_t r = ((c & 0x0F) << 12) |
          ((s[i+1] & 0x3F) << 6) |
          (s[i+2] & 0x3F);
        i += 3;
        return r;
      }
      if ((c >> 3) == 0x1E) {
        char32_t r = ((c & 0x07) << 18) |
          ((s[i+1] & 0x3F) << 12) |
          ((s[i+2] & 0x3F) << 6) |
          (s[i+3] & 0x3F);
        i += 4;
        return r;
      }
      i++;
      return '?';
    }

    vector<char32_t> Decode(const string &Word) {
      vector<char32_t> out;
      for (int i = 0; i < Word.size(); )
        out.push_back(NextUTF8(Word, i));
      return out;
    }

    int CharToIndex(char32_t c) {
      auto it = AlphabetMap.find(c);
      if (it != AlphabetMap.end()) return it->second;
      return 0;
    }

    vector<double> WordToInputVector(const string &Word) {
      string lower = ToLowerUTF8(Word);
      vector<char32_t> W = Decode(lower);

      vector<double> Input(InputLayerSize, 0.0);
      if ((int)W.size() < G) return Input;

      for (int i = 0; i + G <= (int)W.size(); i++) {
        int index = 0;
        for (int j = 0; j < G; j++) {
          int c = CharToIndex(W[i + j]);
          index = index * AlphabetSize + c;
        }
        Input[index] = 1.0;
      }
      return Input;
    }

    vector<double> ActivateLayer(const vector<double> &Input, int LayerIndex) {
      int OutputSize = NodeBiasValues[LayerIndex].size();
      vector<double> Output(OutputSize);
      for (int j = 0; j < OutputSize; j++) {
        double sum = NodeBiasValues[LayerIndex][j];
        for (int i = 0; i < (int)EdgeValues[LayerIndex].size(); i++)
          sum += Input[i] * EdgeValues[LayerIndex][i][j];
        Output[j] = Activation_function(sum);
      }
      return Output;
    }

    void allocate_structure() {
      int totalLayers = HiddenLayerAmount + 1;
      NodeBiasValues.resize(totalLayers);
      EdgeValues.resize(totalLayers);

      NodeBiasValues[0].resize(HiddenLayerSizes[0]);
      EdgeValues[0].resize(InputLayerSize, vector<double>(HiddenLayerSizes[0]));

      for (int i = 1; i < HiddenLayerAmount; i++) {
        NodeBiasValues[i].resize(HiddenLayerSizes[i]);
        EdgeValues[i].resize(HiddenLayerSizes[i - 1], vector<double>(HiddenLayerSizes[i]));
      }

      NodeBiasValues[HiddenLayerAmount].resize(OutputLayerSize);
      EdgeValues[HiddenLayerAmount].resize(HiddenLayerSizes.back(), vector<double>(OutputLayerSize));
    }

    void load_biases(ifstream &in) {
      for (auto &layer : NodeBiasValues)
        for (auto &bias : layer)
          in >> bias;
    }

    void load_weights(ifstream &in) {
      for (auto &layer : EdgeValues)
        for (auto &from : layer)
          for (auto &w : from)
            in >> w;
    }
};
