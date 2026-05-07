#include <bits/stdc++.h>
#include <thread>
#include <mutex>
#include <chrono>
#include <filesystem>
#include <random>
#include <iomanip>
#include "network.h"
using namespace std;
namespace fs = std::filesystem;

const string DEFAULT_DATA_DIR = "data/";
const string DEFAULT_MODEL_DIR = "models/";

string CorrectDataPath = DEFAULT_DATA_DIR + "data.txt";
string ModelPath = DEFAULT_MODEL_DIR + "48_96.mod";

int BATCH_SIZE = 64;
int EPOCHS = 50;
bool VERIFY_MODE = false;
bool CHECK_MODE = false;
double LEARNING_RATE = 0.1;
int THREAD_COUNT = 4;
double POLISH_RATIO = 0.5;

mutex mtx;
bool trainingComplete = false;

const vector<string> POLISH_CHARS = {
    "a", "ą", "b", "c", "ć", "d", "e", "ę", "f", "g", "h",
    "i", "j", "k", "l", "ł", "m", "n", "ń", "o", "ó", "p",
    "q", "r", "s", "ś", "t", "u", "v", "w", "x", "y", "z", "ź", "ż"
};

const int POLISH_ALPHABET_SIZE = POLISH_CHARS.size();

double RandomDouble() {
    return (double(rand()) / RAND_MAX) * 2.0 - 1.0;
}

string GeneratePolishGibberish(int minLen, int maxLen) {
    int L = minLen + rand() % (maxLen - minLen + 1);
    string s;
    for (int i = 0; i < L; i++) {
        int idx = rand() % POLISH_ALPHABET_SIZE;
        s += POLISH_CHARS[idx];
    }
    return s;
}

string GenerateEnglishGibberish(int minLen, int maxLen) {
    int L = minLen + rand() % (maxLen - minLen + 1);
    string s;
    for (int i = 0; i < L; i++) {
        char c = 'a' + rand() % 26;
        s.push_back(c);
    }
    return s;
}

string GenerateMixedGibberish(int minLen, int maxLen) {
    int L = minLen + rand() % (maxLen - minLen + 1);
    string s;
    bool usePolish = (rand() % 100) < 70;
    for (int i = 0; i < L; i++) {
        if (usePolish) {
            int idx = rand() % POLISH_ALPHABET_SIZE;
            s += POLISH_CHARS[idx];
        } else {
            char c = 'a' + rand() % 26;
            s.push_back(c);
        }
    }
    return s;
}

string GenerateGibberish(int minLen, int maxLen) {
    return GenerateMixedGibberish(minLen, maxLen);
}

vector<string> LoadCorrectWords() {
    ifstream in(CorrectDataPath);
    if (!in) throw runtime_error("Cannot open correct words file: " + CorrectDataPath);
    vector<string> v;
    string w;
    while (in >> w) v.push_back(w);
    return v;
}

void CreateModelInteractively() {
    cout << "\n=== INTERACTIVE MODEL CREATION ===\n";
    cout << "Creating new model at: " << ModelPath << "\n\n";
    
    fs::path modelDir = fs::path(ModelPath).parent_path();
    if (!modelDir.empty() && !fs::exists(modelDir)) {
        fs::create_directories(modelDir);
        cout << "Created directory: " << modelDir << "\n";
    }
    
    int G;
    cout << "Enter n-gram size (G) [default: 2]: ";
    string input;
    getline(cin, input);
    if (input.empty()) G = 2;
    else G = stoi(input);
    
    string activation;
    cout << "Enter activation function (sigmoid/relu/tanh) [default: sigmoid]: ";
    getline(cin, activation);
    if (activation.empty()) activation = "sigmoid";
    while (activation != "sigmoid" && activation != "relu" && activation != "tanh") {
        cout << "Invalid. Choose sigmoid/relu/tanh: ";
        getline(cin, activation);
    }
    
    int hiddenLayers;
    cout << "Enter number of hidden layers [default: 1]: ";
    getline(cin, input);
    if (input.empty()) hiddenLayers = 1;
    else hiddenLayers = stoi(input);
    if (hiddenLayers < 0) hiddenLayers = 0;
    
    vector<int> hiddenSizes;
    if (hiddenLayers > 0) {
        cout << "Enter sizes for " << hiddenLayers << " hidden layer(s) separated by spaces [default: 64]: ";
        getline(cin, input);
        if (input.empty()) {
            hiddenSizes.push_back(64);
        } else {
            stringstream ss(input);
            int size;
            while (ss >> size) hiddenSizes.push_back(size);
            while ((int)hiddenSizes.size() < hiddenLayers) hiddenSizes.push_back(64);
        }
    }
    
    int AlphabetSize = 32;
    int InputLayerSize = pow(AlphabetSize, G);
    
    cout << "\n=== MODEL SUMMARY ===\n";
    cout << "Input layer size: " << InputLayerSize << " (32^" << G << ")\n";
    cout << "Polish alphabet size: 32 characters\n";
    for (int i = 0; i < hiddenLayers; i++)
        cout << "Hidden layer " << i+1 << ": " << hiddenSizes[i] << " neurons\n";
    cout << "Output layer: 1 neuron\n";
    cout << "Activation function: " << activation << "\n";
    
    unsigned long long totalWeights = 0;
    int prev = InputLayerSize;
    for (int i = 0; i < hiddenLayers; i++) {
        totalWeights += prev * hiddenSizes[i];
        prev = hiddenSizes[i];
    }
    totalWeights += prev * 1;
    cout << "Total weights: " << totalWeights << "\n\n";
    
    cout << "Create model? (y/n): ";
    getline(cin, input);
    if (input != "y" && input != "Y") {
        cout << "Model creation cancelled.\n";
        exit(0);
    }
    
    ofstream out(ModelPath);
    if (!out) throw runtime_error("Cannot create model file: " + ModelPath);
    
    out << G << "\n";
    out << activation << "\n";
    out << hiddenLayers << "\n";
    for (int size : hiddenSizes) out << size << "\n";
    
    for (int i = 0; i < hiddenLayers; i++)
        for (int j = 0; j < hiddenSizes[i]; j++)
            out << RandomDouble() << "\n";
    for (int j = 0; j < 1; j++) out << RandomDouble() << "\n";
    
    prev = InputLayerSize;
    for (int i = 0; i < hiddenLayers; i++) {
        for (int j = 0; j < prev; j++)
            for (int k = 0; k < hiddenSizes[i]; k++)
                out << RandomDouble() << "\n";
        prev = hiddenSizes[i];
    }
    for (int j = 0; j < prev; j++)
        for (int k = 0; k < 1; k++)
            out << RandomDouble() << "\n";
    
    out.close();
    cout << "Model created successfully at: " << ModelPath << "\n";
}

void printHelp() {
    cout << "Neural Network Trainer - Usage:\n";
    cout << "\n";
    cout << "  ./trainer [OPTIONS]\n";
    cout << "\n";
    cout << "Options:\n";
    cout << "  -h, --help                  Show this help message\n";
    cout << "  -v, --verify                Run verification mode (test on all data)\n";
    cout << "  -c, --check                 Run continuous checking mode\n";
    cout << "  -m, --model <filename>      Specify model filename (default: base.mod)\n";
    cout << "  -d, --data <filename>       Specify correct words filename (default: correct_data_10K.txt)\n";
    cout << "  -b, --batch <batch_size>    Set batch size (default: 64)\n";
    cout << "  -e, --epoch <epochs>        Set number of epochs (default: 50)\n";
    cout << "  -l, --learn <learning_rate> Set learning rate (default: 0.1)\n";
    cout << "  -t, --thread <num>          Set number of threads (default: 4)\n";
    cout << "  -r, --ratio <ratio>         Ratio of Polish to gibberish (0.37 = 37% Polish, default: 0.5)\n";
    cout << "\n";
    cout << "Examples:\n";
    cout << "  ./trainer                               # Show help\n";
    cout << "  ./trainer -m mymodel.mod -d data.txt    # Train with custom files\n";
    cout << "  ./trainer -b 128 -e 100 -l 0.05         # Train with custom parameters\n";
    cout << "  ./trainer -v -m mymodel.mod             # Verify model on all data\n";
    cout << "  ./trainer -c -m mymodel.mod             # Interactive testing mode\n";
    cout << "  ./trainer -t 8 -r 0.37                  # Train with 37% Polish words ratio\n";
    cout << "\n";
}

void continuousCheck(NeuralNetwork &net, vector<string> &correct) {
    cout << "\n=== CONTINUOUS CHECK MODE ===\n";
    cout << "Type words to check (or 'quit' to exit, 'random' for random word, 'gib' for random gibberish)\n";
    cout << "=====================================\n";
    
    string input;
    while (true) {
        cout << "\n> ";
        getline(cin, input);
        
        if (input == "quit" || input == "exit") break;
        else if (input == "random") {
            input = correct[rand() % correct.size()];
            cout << "Random real word: " << input << "\n";
        }
        else if (input == "gib" || input == "gibberish") {
            input = GeneratePolishGibberish(3, 12);
            cout << "Random gibberish: " << input << "\n";
        }
        
        double certainty = net.Calculate(input);
        string prediction = (certainty > 0.5) ? "REAL (Polish word)" : "GIBBERISH (fake word)";
        double confidence = (certainty > 0.5) ? certainty : (1.0 - certainty);
        
        cout << "  Prediction: " << prediction << "\n";
        cout << "  Certainty: " << fixed << setprecision(4) << certainty << "\n";
        cout << "  Confidence: " << confidence * 100 << "%\n";
    }
}

void printProgressBar(int current, int total, int barWidth = 50) {
    float progress = (float)current / total;
    int pos = barWidth * progress;
    
    cout << "\r[";
    for (int i = 0; i < barWidth; i++) {
        if (i < pos) cout << "=";
        else if (i == pos) cout << ">";
        else cout << " ";
    }
    cout << "] " << int(progress * 100.0) << "% (" << current << "/" << total << ")";
    cout.flush();
}

void verifyMode(NeuralNetwork &net, vector<string> &correct) {
    cout << "\n=== VERIFICATION MODE ===\n";
    cout << "Testing on all " << correct.size() << " real words...\n";
    cout << "Generating " << correct.size() << " gibberish words...\n";
    cout << "Polish ratio: " << POLISH_RATIO * 100 << "%\n";
    cout << "==========================\n\n";
    
    double totalRealCertainty = 0.0;
    int realCorrect = 0;
    vector<pair<string, double>> allRealResults;
    
    cout << "Testing real words:\n";
    for (int i = 0; i < (int)correct.size(); i++) {
        const string &word = correct[i];
        double certainty = net.Calculate(word);
        totalRealCertainty += certainty;
        allRealResults.push_back({word, certainty});
        if (certainty > 0.5) realCorrect++;
        printProgressBar(i + 1, correct.size());
    }
    cout << "\n\n";
    
    double totalFakeCertainty = 0.0;
    int fakeCorrect = 0;
    vector<pair<string, double>> allFakeResults;
    
    cout << "Testing gibberish words:\n";
    for (int i = 0; i < (int)correct.size(); i++) {
        string gibberish = GenerateGibberish(4, 12);
        double certainty = net.Calculate(gibberish);
        totalFakeCertainty += certainty;
        allFakeResults.push_back({gibberish, certainty});
        if (certainty <= 0.5) fakeCorrect++;
        printProgressBar(i + 1, correct.size());
    }
    cout << "\n\n";
    
    cout << left << setw(35) << "REAL WORDS (100 random samples)" << setw(15) << "Certainty" << "Result\n";
    cout << string(60, '-') << "\n";
    
    vector<int> randomIndices;
    for (int i = 0; i < 100 && i < (int)allRealResults.size(); i++) {
        int idx = rand() % allRealResults.size();
        randomIndices.push_back(idx);
    }
    
    for (int idx : randomIndices) {
        auto &res = allRealResults[idx];
        string displayWord = res.first;
        if (displayWord.length() > 30) displayWord = displayWord.substr(0, 27) + "...";
        cout << left << setw(35) << displayWord
             << setw(15) << fixed << setprecision(4) << res.second
             << (res.second > 0.5 ? "✓ REAL" : "✗ GIBBERISH") << "\n";
    }
    
    cout << "\n" << left << setw(35) << "GIBBERISH WORDS (100 random samples)" << setw(15) << "Certainty" << "Result\n";
    cout << string(60, '-') << "\n";
    
    randomIndices.clear();
    for (int i = 0; i < 100 && i < (int)allFakeResults.size(); i++) {
        int idx = rand() % allFakeResults.size();
        randomIndices.push_back(idx);
    }
    
    for (int idx : randomIndices) {
        auto &res = allFakeResults[idx];
        string displayWord = res.first;
        if (displayWord.length() > 30) displayWord = displayWord.substr(0, 27) + "...";
        cout << left << setw(35) << displayWord
             << setw(15) << fixed << setprecision(4) << res.second
             << (res.second <= 0.5 ? "✓ GIBBERISH" : "✗ REAL") << "\n";
    }
    
    double avgRealCertainty = totalRealCertainty / correct.size();
    double avgFakeCertainty = totalFakeCertainty / correct.size();
    int totalCorrect = realCorrect + fakeCorrect;
    int totalTests = correct.size() * 2;
    double overallAccuracy = (double)totalCorrect / totalTests * 100;
    
    int truePositive = realCorrect;
    int falseNegative = correct.size() - realCorrect;
    int trueNegative = fakeCorrect;
    int falsePositive = correct.size() - fakeCorrect;
    
    double precision = (truePositive + falsePositive > 0) ? (double)truePositive / (truePositive + falsePositive) * 100 : 0;
    double recall = (double)truePositive / correct.size() * 100;
    double f1 = (precision + recall > 0) ? 2 * (precision * recall) / (precision + recall) : 0;
    
    cout << "\n\n=== VERIFICATION RESULTS ===\n";
    cout << string(35, '=') << "\n";
    cout << "REAL WORDS (all " << correct.size() << "):\n";
    cout << "  Average certainty: " << fixed << setprecision(4) << avgRealCertainty << "\n";
    cout << "  Correctly classified: " << realCorrect << "/" << correct.size() 
         << " (" << (double)realCorrect / correct.size() * 100 << "%)\n";
    
    cout << "\nGIBBERISH (all " << correct.size() << " generated):\n";
    cout << "  Average certainty: " << fixed << setprecision(4) << avgFakeCertainty << "\n";
    cout << "  Correctly classified: " << fakeCorrect << "/" << correct.size() 
         << " (" << (double)fakeCorrect / correct.size() * 100 << "%)\n";
    
    cout << "\nOVERALL:\n";
    cout << "  Accuracy: " << totalCorrect << "/" << totalTests << " (" << overallAccuracy << "%)\n";
    cout << "  Real-Fake separation: " << (avgRealCertainty - avgFakeCertainty) << "\n";
    
    cout << "\nCONFUSION MATRIX:\n";
    cout << "                 Predicted\n";
    cout << "                REAL    FAKE\n";
    cout << "Actual  REAL   " << setw(4) << truePositive << "     " << setw(4) << falseNegative << "\n";
    cout << "        FAKE   " << setw(4) << falsePositive << "     " << setw(4) << trueNegative << "\n";
    
    cout << "\nMETRICS:\n";
    cout << "  Precision: " << fixed << setprecision(2) << precision << "%\n";
    cout << "  Recall:    " << fixed << setprecision(2) << recall << "%\n";
    cout << "  F1 Score:  " << fixed << setprecision(2) << f1 << "%\n";
    cout << string(35, '=') << "\n";
}

void trainWorker(NeuralNetwork &net, vector<string> &correct, int start, int end, 
                 double learningRate, double &totalLoss, double &correctPredictions, 
                 int &processedCount) {
    double localLoss = 0.0;
    double localCorrect = 0.0;
    
    for (int step = start; step < end; step++) {
        bool isPolish = ((double)rand() / RAND_MAX) < POLISH_RATIO;
        string word;
        
        if (isPolish)
            word = correct[rand() % correct.size()];
        else
            word = GenerateGibberish(3, 10);
        
        double target = isPolish ? 1.0 : 0.0;
        
        double output = net.Calculate(word);
        double loss = 0.5 * (output - target) * (output - target);
        localLoss += loss;
        
        if ((output > 0.5 && target == 1.0) || (output <= 0.5 && target == 0.0))
            localCorrect++;
        
        net.Train(word, target, learningRate);
    }
    
    lock_guard<mutex> lock(mtx);
    totalLoss += localLoss;
    correctPredictions += localCorrect;
    processedCount += (end - start);
}

int main(int argc, char* argv[]) {
    if (argc == 1) {
        printHelp();
        return 0;
    }
    
    srand(time(0));
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printHelp();
            return 0;
        }
        else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verify") == 0) {
            VERIFY_MODE = true;
        }
        else if (strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--check") == 0) {
            CHECK_MODE = true;
        }
        else if (strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) {
            if (i + 1 >= argc) { cerr << "Error: --model requires a filename\n"; return 1; }
            ModelPath = DEFAULT_MODEL_DIR + string(argv[i + 1]);
            i++;
        }
        else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--data") == 0) {
            if (i + 1 >= argc) { cerr << "Error: --data requires a filename\n"; return 1; }
            CorrectDataPath = DEFAULT_DATA_DIR + string(argv[i + 1]);
            i++;
        }
        else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--batch") == 0) {
            if (i + 1 >= argc) { cerr << "Error: --batch requires a batch size\n"; return 1; }
            BATCH_SIZE = atoi(argv[i + 1]);
            if (BATCH_SIZE <= 0) { cerr << "Error: Batch size must be positive\n"; return 1; }
            i++;
        }
        else if (strcmp(argv[i], "-e") == 0 || strcmp(argv[i], "--epoch") == 0) {
            if (i + 1 >= argc) { cerr << "Error: --epoch requires number of epochs\n"; return 1; }
            EPOCHS = atoi(argv[i + 1]);
            if (EPOCHS <= 0) { cerr << "Error: Epochs must be positive\n"; return 1; }
            i++;
        }
        else if (strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--learn") == 0) {
            if (i + 1 >= argc) { cerr << "Error: --learn requires learning rate\n"; return 1; }
            LEARNING_RATE = atof(argv[i + 1]);
            if (LEARNING_RATE <= 0) { cerr << "Error: Learning rate must be positive\n"; return 1; }
            i++;
        }
        else if (strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--thread") == 0) {
            if (i + 1 >= argc) { cerr << "Error: --thread requires number of threads\n"; return 1; }
            THREAD_COUNT = atoi(argv[i + 1]);
            if (THREAD_COUNT <= 0) { cerr << "Error: Thread count must be positive\n"; return 1; }
            i++;
        }
        else if (strcmp(argv[i], "-r") == 0 || strcmp(argv[i], "--ratio") == 0) {
            if (i + 1 >= argc) { cerr << "Error: --ratio requires a value\n"; return 1; }
            POLISH_RATIO = atof(argv[i + 1]);
            if (POLISH_RATIO < 0 || POLISH_RATIO > 1) { cerr << "Error: Ratio must be between 0 and 1\n"; return 1; }
            i++;
        }
        else {
            cerr << "Error: Unknown parameter: " << argv[i] << "\n";
            cout << "Use -h or --help for usage information\n";
            return 1;
        }
    }
    
    if (VERIFY_MODE && CHECK_MODE) {
        cerr << "Error: Cannot use both --verify and --check together\n";
        return 1;
    }
    
    if (!VERIFY_MODE && !CHECK_MODE) {
        ifstream test(ModelPath);
        if (!test.good()) {
            cout << "Model file not found at: " << ModelPath << "\n";
            cout << "Would you like to create a new model interactively? (y/n): ";
            string answer;
            getline(cin, answer);
            if (answer == "y" || answer == "Y") CreateModelInteractively();
            else { cout << "Exiting.\n"; return 1; }
        }
    }
    
    NeuralNetwork net(ModelPath);
    
    vector<string> correct;
    try {
        correct = LoadCorrectWords();
        cout << "Loaded " << correct.size() << " correct words from: " << CorrectDataPath << "\n";
    } catch (const exception &e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    
    if (VERIFY_MODE) {
        verifyMode(net, correct);
        return 0;
    }
    
    if (CHECK_MODE) {
        continuousCheck(net, correct);
        return 0;
    }
    
    cout << "\n=== TRAINING MODE ===\n";
    cout << "Model: " << ModelPath << "\n";
    cout << "Data: " << CorrectDataPath << "\n";
    cout << "Polish ratio: " << POLISH_RATIO * 100 << "%\n";
    cout << "Batch size: " << BATCH_SIZE << "\n";
    cout << "Epochs: " << EPOCHS << "\n";
    cout << "Learning rate: " << LEARNING_RATE << "\n";
    cout << "Threads: " << THREAD_COUNT << "\n";
    cout << "=====================\n";
    cout << "Training started\n\n";
    
    double bestLoss = 1e9;
    auto startTime = chrono::high_resolution_clock::now();
    
    vector<double> epochLosses(EPOCHS);
    vector<double> epochAccuracies(EPOCHS);
    vector<double> epochRealAvgs(EPOCHS);
    vector<double> epochFakeAvgs(EPOCHS);
    
    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double totalLoss = 0.0;
        double correctPredictions = 0.0;
        
        vector<thread> threads;
        int samplesPerThread = BATCH_SIZE / THREAD_COUNT;
        int remainder = BATCH_SIZE % THREAD_COUNT;
        
        vector<double> threadLosses(THREAD_COUNT, 0.0);
        vector<double> threadCorrect(THREAD_COUNT, 0.0);
        vector<int> threadProcessed(THREAD_COUNT, 0);
        
        int currentStart = 0;
        for (int t = 0; t < THREAD_COUNT; t++) {
            int threadEnd = currentStart + samplesPerThread + (t < remainder ? 1 : 0);
            
            threads.emplace_back([&, t, currentStart, threadEnd]() {
                double localLoss = 0.0;
                double localCorrect = 0.0;
                
                for (int step = currentStart; step < threadEnd; step++) {
                    bool isPolish = ((double)rand() / RAND_MAX) < POLISH_RATIO;
                    string word;
                    
                    if (isPolish)
                        word = correct[rand() % correct.size()];
                    else
                        word = GenerateGibberish(3, 10);
                    
                    double target = isPolish ? 1.0 : 0.0;
                    
                    double output = net.Calculate(word);
                    double loss = 0.5 * (output - target) * (output - target);
                    localLoss += loss;
                    
                    if ((output > 0.5 && target == 1.0) || (output <= 0.5 && target == 0.0))
                        localCorrect++;
                    
                    net.Train(word, target, LEARNING_RATE);
                }
                
                threadLosses[t] = localLoss;
                threadCorrect[t] = localCorrect;
                threadProcessed[t] = threadEnd - currentStart;
            });
            
            currentStart += samplesPerThread + (t < remainder ? 1 : 0);
        }
        
        for (auto &t : threads) {
            if (t.joinable()) t.join();
        }
        
        for (int t = 0; t < THREAD_COUNT; t++) {
            totalLoss += threadLosses[t];
            correctPredictions += threadCorrect[t];
        }
        
        double avgLoss = totalLoss / BATCH_SIZE;
        double accuracy = (correctPredictions / BATCH_SIZE) * 100;
        
        epochLosses[epoch-1] = avgLoss;
        epochAccuracies[epoch-1] = accuracy;
        
        if (avgLoss < bestLoss) {
            bestLoss = avgLoss;
            net.SaveModel(ModelPath + ".best");
        }
        
        int testSamples = 200;
        double valReal = 0.0, valFake = 0.0;
        for (int i = 0; i < testSamples; i++) {
            valReal += net.Calculate(correct[rand() % correct.size()]);
            valFake += net.Calculate(GenerateGibberish(3, 10));
        }
        valReal /= testSamples;
        valFake /= testSamples;
        
        epochRealAvgs[epoch-1] = valReal;
        epochFakeAvgs[epoch-1] = valFake;
        
        printProgressBar(epoch, EPOCHS);
        
        cout << " | Loss: " << fixed << setprecision(6) << avgLoss
             << " | Acc: " << setprecision(2) << accuracy << "%"
             << " | R:" << setprecision(3) << valReal
             << " F:" << valFake;
    }
    
    cout << "\n\n";
    auto endTime = chrono::high_resolution_clock::now();
    auto totalElapsed = chrono::duration_cast<chrono::seconds>(endTime - startTime).count();
    
    net.SaveModel(ModelPath);
    
    cout << "\n=== TRAINING SUMMARY ===\n";
    cout << string(80, '=') << "\n";
    cout << left << setw(8) << "Epoch"
         << setw(12) << "Loss"
         << setw(12) << "Accuracy"
         << setw(12) << "Real Avg"
         << setw(12) << "Fake Avg"
         << setw(12) << "Separation" << "\n";
    cout << string(80, '-') << "\n";
    
    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double separation = epochRealAvgs[epoch-1] - epochFakeAvgs[epoch-1];
        cout << left << setw(8) << epoch
             << setw(12) << fixed << setprecision(6) << epochLosses[epoch-1]
             << setw(12) << setprecision(2) << epochAccuracies[epoch-1]
             << setw(12) << setprecision(4) << epochRealAvgs[epoch-1]
             << setw(12) << setprecision(4) << epochFakeAvgs[epoch-1]
             << setw(12) << setprecision(4) << separation << "\n";
        
        if (epochLosses[epoch-1] == bestLoss) {
            cout << "                          ^ Best model saved\n";
        }
    }
    
    cout << string(80, '=') << "\n";
    cout << "\nTraining finished!\n";
    cout << "Total training time: " << totalElapsed << " seconds\n";
    cout << "Model saved to: " << ModelPath << "\n";
    cout << "Best model saved to: " << ModelPath << ".best (epoch with lowest loss: " 
         << (min_element(epochLosses.begin(), epochLosses.end()) - epochLosses.begin() + 1) << ")\n";
    
    return 0;
}
