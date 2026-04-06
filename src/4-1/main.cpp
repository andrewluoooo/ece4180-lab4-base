#define CODEMAKER
#include <ECE4180MasterMind.h>

#include <DealerClassifier_inferencing.h>

CodeMaker dealer;
uint8_t dealerStyle;


void classifyDealerStyle(uint8_t* code) {
    // TODO: Calculate the same features used in training
    // Feel free to make whatever helper functions you might need, also you can find the
    // original implementations to reverse engineer in the library under generateBiasedCode()
    int uniqueCount = 0;
    int isDescending = 0;
    int maxV = 0;

    // TODO: Populate a float array of features with the following order:
    // code[0], code[1], code[2], code[3], uniqueCount, isDescending, maxV

    // Calculate uniqueCount
    bool seen[6] = {false, false, false, false, false, false};
    uniqueCount = 0;
    for (int i = 0; i < 4; ++i) {
        if (!seen[code[i]]) {
            seen[code[i]] = true;
            uniqueCount++;
        }
    }

    // Calculate isDescending: 1 if strictly descending, 0 otherwise
    isDescending = 1;
    for (int i = 0; i < 3; ++i) {
        if (code[i] <= code[i+1]) {
            isDescending = 0;
            break;
        }
    }

    // Calculate maxV
    maxV = code[0];
    for (int i = 1; i < 4; ++i) {
        if (code[i] > maxV) {
            maxV = code[i];
        }
    }

    float features[7] = {
        static_cast<float>(code[0]),
        static_cast<float>(code[1]),
        static_cast<float>(code[2]),
        static_cast<float>(code[3]),
        static_cast<float>(uniqueCount),
        static_cast<float>(isDescending),
        static_cast<float>(maxV)
    };

    // Wrap your features for the EON compiler
    signal_t signal;
    numpy::signal_from_buffer(features, 7, &signal);

    // Run inference
    ei_impulse_result_t result = { 0 };
    EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

    // Serial.println("CHECKING IF IMPULSE IS OKAY");
    if (res != EI_IMPULSE_OK) return;

    // Print the results (the Style Probabilities)
    Serial.printf("Predictions (DSP: %d ms, NN: %d ms)\n", 
                  result.timing.dsp, result.timing.classification);
    
    for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
        Serial.printf("    %s: %.2f\n", result.classification[ix].label, 
                                        result.classification[ix].value); 
    }
}


void setup() {
  Serial.begin(9600);
  delay(2000);   // allow serial to attach

  // Serial.println("GOOD MORNING DIRTBAGS");
  
  dealer.setup();
  dealerStyle = static_cast<uint>(random(0,3));
  // pinMode(6, INPUT_PULLDOWN);
}

void loop() {
  // put your main code here, to run repeatedly:
  // if (digitalRead(6)){
  dealer.generateBiasedCode(dealerStyle);
  uint8_t code[4];
  dealer.printCode();
  dealer.getCode(code);
  classifyDealerStyle(code);
  delay(1000);
  // }
}