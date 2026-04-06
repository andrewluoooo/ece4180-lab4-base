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

// int* TIMG_T0CONFIG_REG = (int *) 0x6001F000;
// int* TIMG_T0LO_REG = (int *) 0x6001F004;
// int* TIMG_T0HI_REG = (int *) 0x6001F008;
// int* TIMG_T0UPDATE_REG = (int *) 0x6001F00C;
// int* TIMG_T0ALARMLO_REG = (int *) 0x6001F010;
// int* TIMG_T0ALARMHI_REG = (int *) 0x6001F014;
// int* TIMG_T0LOADLO_REG = (int *) 0x6001F018;
// int* TIMG_T0LOADHI_REG = (int *) 0x6001F01C;
// int* TIMG_T0LOAD_REG = (int *) 0x6001F020;


float classifierConfidence[3] = {0, 0, 0}; // [descending, low_numbers, two_pairs] - Model is in different order than style selection
uint8_t dealerStyle; // Randomly generated dealer style
uint8_t currentDealerStyle; // What the ML will recognize as the dealer's style

// millis_clone using explicit MMIO magic
// int millis_clone() {
//   *TIMG_T0UPDATE_REG = 0xFFFFFFFF;
//   uint32_t low = *TIMG_T0LO_REG;
//   uint32_t high = *TIMG_T0HI_REG;
//   uint64_t count = ((uint64_t)high << 32) | low;
//   return count;
// }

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

    // // Print the results (the Style Probabilities)
    // Serial.printf("Predictions (DSP: %d ms, NN: %d ms)\n", 
    //               result.timing.dsp, result.timing.classification);
    
    for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
        // Serial.printf("    %s: %.2f\n", result.classification[ix].label, // Fixed the map backwards problem
        //                                 result.classification[ix].value);
        // TODO: Update your confidences with these classifications
        classifierConfidence[ix] =
            (1.0f - kEmaAlpha) * classifierConfidence[ix] +
            kEmaAlpha * result.classification[ix].value;
    }
}
static bool codeMatchesDealerStyle(const uint8_t* c, uint8_t style) {
  // checking if the input possibility matches the style that we are predicting through the ML model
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
      // if (!codeMatchesDealerStyle(possibilities[i], predictedStyle)) {
      //   active[i] = false;
      // }
      active[i] = codeMatchesDealerStyle(possibilities[i], predictedStyle);
    }
}

int getBestGuess() {
    int bestGuessIdx = -1;
    int minMaxRemaining = 2000;

    Serial.println("Calculating best guess...");
    // uint32_t start = millis_clone();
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

void startGuessing(){
  // Have the dealer set up some random, unbiased code
  dealer.generateCode();
  dealer.printCode();

  // Generate the full tree of possibilities
  populateArray(possibilities, ARRAY_SIZE);
    
  // Knuth's classic starting guess is often 0011 (e.g., Red-Red-Green-Green)
  currentGuessIdx = 7; // Index for 0011 or similar
  gameRunning = true;
  turns = 0;
}

void setup() {
  // *TIMG_T0CONFIG_REG = 0;
  // *TIMG_T0CONFIG_REG |= (1 << 9); //set xtal
  // *TIMG_T0CONFIG_REG |= (0x9C40 << 13); //set prescale
  // *TIMG_T0CONFIG_REG |= (1 << 30); //set increment
 
  // *TIMG_T0LOADLO_REG = 0;
  // *TIMG_T0LOADHI_REG = 0;
  // *TIMG_T0LOAD_REG = 0xFFFFFFFF;
 
  // *TIMG_T0CONFIG_REG |= (1 << 31);  

  Serial.begin(9600);
  delay(2000);   // allow serial to attach

  dealer.setup();
  pinMode(0, INPUT_PULLDOWN);
  dealerStyle = static_cast<uint>(random(0,3));
  startGuessing();
}

void loop() {
    // uint8_t* guess = possibilities[static_cast<uint8_t>(random(0, 1296))];
  // TODO: Run the AI Model a few times to get an idea of what random code the dealer is using
  // Remember to use generateBiasedCode(style) instead of generateCode()
  for (int i = 0; i < 3; i++) {
    classifierConfidence[i] = 0.0f;
  }
  const int kProfileSamples = 8;
  for (int s = 0; s < kProfileSamples; s++) {
    dealer.generateBiasedCode(dealerStyle); // feed a pre-set style for training

    // classifying the actual dealer code
    uint8_t code[4];
    dealer.getCode(code);
    classifyDealerStyle(code);
  }
  // TODO: Decide what the model thinks is the best style
  // Any reasonable approach is fine, I did running average but majority vote is also great

  // finding best style through the highest confidence
  int winningStyle = 0;
  float bestConf = classifierConfidence[0];
  for (int i = 1; i < 3; i++) {
    if (classifierConfidence[i] > bestConf) {
      bestConf = classifierConfidence[i];
      winningStyle = i;
    }
  }

  Serial.print("DEALER PROFILED: ");
  Serial.println(winningStyle == 0 ? "DESCENDING" : 
                  winningStyle == 1 ? "LOW_NUMBERS" : "TWO_PAIRS");
  delay(3000); // Delay for readability

  //classify the actual code 
  // classifyDealerStyle(uint8_t *code);

  // I accidentally trained the model's outputs to be different from the inputs to the dealer
  currentDealerStyle = (winningStyle == 0 ? 1 : winningStyle == 1 ? 0 : 2);  // Fixes the ordering, the model outputs are backwards
  
  // TODO: Run it again several times using the pre-prune function 
  // to narrow down the list of possibilities before starting guessing
  // You should notice a significant increase in efficiency after the initial pre-prune step

  // now we preprune all possibilities that do not fit with the found style
  prePrune(currentDealerStyle);
  while (gameRunning) {
    uint8_t* guess = possibilities[currentGuessIdx];

    Serial.print("Guess: ");
    for (uint8_t i = 0; i < 4; i++){
        Serial.print(colorChar[guess[i]]);
        Serial.print(" ");
    }
    Serial.println();

    uint8_t results[2];
    dealer.checkGuess(results, guess);
    Serial.print("Right: ");
    dealer.printCode();
    // correct position and color | correct color wrong position
    Serial.printf("Results: %d | %d \n\n", results[0], results[1]);

    if (results[0] == 4) {
      Serial.printf("I solved it in %d turns! Somethin' light.  :) \n", turns);
      gameRunning = false;
    } else {
      Serial.println("Narrowing down");
      // active[currentGuessIdx] = false;
      prune(guess, results);
      currentGuessIdx = getBestGuess();
      turns++;
    }
    delay(1000);
  }
  
  if (digitalRead(0)){
    gameRunning = true;
    startGuessing();
  }
  
}

