#define CODEMAKER
#include <ECE4180MasterMind.h>

#include <DealerClassifier_inferencing.h>

CodeMaker dealer;

#define ARRAY_SIZE 1296   // 6^4
#define VECTOR_SIZE 4
#define BASE 6

uint8_t possibilities[ARRAY_SIZE][VECTOR_SIZE];
bool active[ARRAY_SIZE];

int currentGuessIdx;
uint8_t turns;
bool gameRunning;

float classifierConfidence[3] = {0, 0, 0}; // [descending, low_numbers, two_pairs] - Model is in different order than style selection
uint8_t dealerStyle; // Randomly generated dealer style
uint8_t currentDealerStyle; // What the ML will recognize as the dealer's style

// Use this as opposed to division because it's cheaper (I think)
// Generates the tree
void populateArray(uint8_t (*array)[VECTOR_SIZE], uint32_t size) {
  uint8_t counters[VECTOR_SIZE] = {0};

  for (uint32_t i = 0; i < size; i++) {
    active[i] = true;
    // Copy current vector
    memcpy(array[i], counters, VECTOR_SIZE);

    counters[0]++;
    for (uint8_t k = 0; k < VECTOR_SIZE - 1; k++) {
      if (counters[k] >= BASE) {
        counters[k] = 0;
        counters[k + 1]++;
      }
    }
  }
}

void prune(uint8_t* lastGuess, uint8_t* results) {
    for (int i = 0; i < ARRAY_SIZE; i++) {
        if (!active[i]) continue; // Already pruned

        // "If possibilities[i] was the secret, what feedback would it give?"
        uint8_t reference[2];
        dealer.compare(reference, possibilities[i], lastGuess);

        // Remove possible answers that do not match
        if (reference[0] != results[0] || reference[1] != results[1]) {
            active[i] = false; 
        } 
    }
}

int getBestGuess() {
    int bestGuessIdx = -1;
    int minMaxRemaining = 2000;

    Serial.println("Calculating best guess...");
    uint32_t start = millis();

    for (int i = 0; i < ARRAY_SIZE; i++) {
        if (i == 0) {
            int activeCount = 0;
            for(int k=0; k<ARRAY_SIZE; k++) if(active[k]) activeCount++;
            Serial.printf("Active codes remaining: %d\n", activeCount);
        }
        // Heartbeat print every 200 iterations so you know it hasn't crashed
        if (i % 200 == 0) Serial.print("."); 

        // KNUTH'S RULE: We can guess ANY code (even inactive ones)
        // to gain maximum information. Equivalent to in Wordle when you have something
        // like _ATCH so you guess PLUMB to narrow it down even if it doesn't work
        
        int scoreCount[5][5] = {0}; 
        for (int j = 0; j < ARRAY_SIZE; j++) {
            if (!active[j]) continue;
            
            uint8_t check[2];
            dealer.compare(check, possibilities[i], possibilities[j]);
            scoreCount[check[0]][check[1]]++;
        }

        int maxForThisGuess = 0;
        for(int b=0; b<=4; b++) {
            for(int w=0; w<=4; w++) {
                if(scoreCount[b][w] > maxForThisGuess) 
                    maxForThisGuess = scoreCount[b][w];
            }
        }

        if (maxForThisGuess < minMaxRemaining) {
            minMaxRemaining = maxForThisGuess;
            bestGuessIdx = i;
        } // If it's a tie, prefer a code that could actually be the secret
        else if (maxForThisGuess == minMaxRemaining && active[i] && !active[bestGuessIdx]) {
            bestGuessIdx = i;
        }
    }
    
    Serial.printf("\nDone! Took %d ms. Best Index: %d\n", (millis() - start), bestGuessIdx);
    return bestGuessIdx;
}

void classifyDealerStyle(uint8_t* code) {
    // TODO: See Part 1
    static constexpr float kEmaAlpha = 0.35f;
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


    // Wrap the features for the EON compiler
    signal_t signal;
    numpy::signal_from_buffer(features, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);

    // Run inference
    ei_impulse_result_t result = { 0 };
    EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

    if (res != EI_IMPULSE_OK) return;

    // Print the results (the Style Probabilities)
    // Serial.printf("Predictions (DSP: %d ms, NN: %d ms)\n", 
    //               result.timing.dsp, result.timing.classification);
    
    // for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
    //     Serial.printf("    %s: %.2f\n", result.classification[ix].label, // Fixed the map backwards problem
    //                                     result.classification[ix].value);
    //     // TODO: Update your confidences with these classifications
    //     classifierConfidence[ix] =
    //         (1.0f - kEmaAlpha) * classifierConfidence[ix] +
    //         kEmaAlpha * result.classification[ix].value;
    // }
}

// True iff this code could be produced by generateBiasedCode(style) (same constraints as Part 1 features).
static bool codeMatchesDealerStyle(const uint8_t* c, uint8_t style) {
  switch (style) {
    case 0: // low numbers only
      for (int i = 0; i < 4; i++) {
        if (c[i] > 2) return false;
      }
      return true;
    case 1: // unique pegs, strictly descending
      return (c[0] > c[1]) && (c[1] > c[2]) && (c[2] > c[3]);
    case 2: { // two pairs; CodeMaker never uses color 0 in this style
      for (int i = 0; i < 4; i++) {
        if (c[i] == 0) return false;
      }
      int cnt[6] = {0};
      for (int i = 0; i < 4; i++) cnt[c[i]]++;
      int pairs = 0;
      for (int i = 0; i < 6; i++) {
        if (cnt[i] == 2) pairs++;
        else if (cnt[i] != 0 && cnt[i] != 2) return false;
      }
      return pairs == 2;
    }
    default:
      return false;
  }
}

void prePrune(uint8_t predictedStyle) {
    // TODO: Prune the array of possibilities to remove anything that doesn't match your recognized style
    // Similar to prune, but we're now removing things that don't match the given style
    // Similar logic as classifying the dealer's style from last part
    for (int i = 0; i < ARRAY_SIZE; i++) {
      if (!active[i]) continue;
      if (!codeMatchesDealerStyle(possibilities[i], predictedStyle)) {
        active[i] = false;
      }
    }
}

void setup() {
    Serial.begin(9600);
    delay(2000);   // allow serial to attach
    dealer.setup();
    gameRunning = true;
    dealerStyle = static_cast<uint>(random(0,3));
}

void loop() {
  uint8_t result[2];
  populateArray(possibilities, ARRAY_SIZE);
  // dealer.printCode();
  // TODO: Run the AI Model a few times to get an idea of what random code the dealer is using
  // Remember to use generateBiasedCode(style) instead of generateCode()
  for (int i = 0; i < 3; i++) {
    classifierConfidence[i] = 0.0f;
  }
  const int kProfileSamples = 8;
  for (int s = 0; s < kProfileSamples; s++) {
    dealer.generateBiasedCode(dealerStyle);
    uint8_t code[4];
    dealer.getCode(code);
    classifyDealerStyle(code);
  }
  // TODO: Decide what the model thinks is the best style
  // Any reasonable approach is fine, I did running average but majority vote is also great
  int winningStyle = 0;
  float bestConf = classifierConfidence[0];
  for (int i = 1; i < 3; i++) {
    if (classifierConfidence[i] > bestConf) {
      bestConf = classifierConfidence[i];
      winningStyle = i;
    }
  }

  // Serial.print("DEALER PROFILED: ");
  // Serial.println(winningStyle == 0 ? "DESCENDING" : 
  //                 winningStyle == 1 ? "LOW_NUMBERS" : "TWO_PAIRS");
  delay(3000); // Delay for readability

  // I accidentally trained the model's outputs to be different from the inputs to the dealer
  currentDealerStyle = (winningStyle == 0 ? 1 : winningStyle == 1 ? 0 : 2);  // Fixes the ordering, the model outputs are backwards
  
  // TODO: Run it again several times using the pre-prune function 
  // to narrow down the list of possibilities before starting guessing
  // You should notice a significant increase in efficiency after the initial pre-prune step

  uint8_t guess;
  prePrune(currentDealerStyle);
  guess = getBestGuess();
  // Run at the end
  uint8_t* best_guess = possibilities[getBestGuess()];
  dealer.checkGuess(result, best_guess);
  Serial.printf("GUESS:\n");
  for (uint8_t i = 0; i < 4; i++){
      Serial.print(colorChar[best_guess[i]]);
      Serial.print(" ");
  }
  Serial.println();
  Serial.printf("RIGHT: ");
  dealer.printCode();
  // dealer.getCode();
  // correct position and color | correct color wrong position
  Serial.printf("RESULTS: %d | %d \n", result[0], result[1]);
  if (result[0] == 4) {
    Serial.printf("I solved it in %d turns! Somethin' light.  :) \n", turns);
  } else {
    Serial.println("Narrowing down");
    // active[currentGuessIdx] = false;
    prune(best_guess, result);
    currentGuessIdx = getBestGuess();
    turns++;
  }
  delay(1000);
// while(1);     // Blocking while so this doesn't loop endlessly
}
