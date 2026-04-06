#include "CodeMaker/CodeMaker.h"
#include "portmacro.h"
#include "projdefs.h"
#include <Arduino.h>

// --- Include whatever FreeRTOS libraries you might need ---
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>

// --- Declare Semaphore and Mutex Stuff ---
SemaphoreHandle_t btnSemaphore = nullptr;

// --- Define MasterMind stuff ---
#define CODEMAKER
#define CODEBREAKER
#include <ECE4180MasterMind.h>
#include <DealerClassifier_inferencing.h>

CodeMaker dealer;
CodeBreaker player;


// Creating queue for inter-thread communication
xQueueHandle guessQueue = xQueueCreate(4, 4 * sizeof(uint8_t));

xQueueHandle resultQueue = xQueueCreate(4, 2 * sizeof(uint8_t));

// --- Define BLE stuff ---
#include <NimBLEDevice.h>
#include <NimBLECharacteristic.h>
#include <Adafruit_NeoPixel.h>
 
#define LED_PIN     8     // Data pin connected to onboard RGB LED
#define NUM_LEDS    1     // Only one LED on board
 
Adafruit_NeoPixel pixel(NUM_LEDS, LED_PIN, NEO_GRB + NEO_KHZ800);
 
uint32_t pixelColors[6] = {
  pixel.Color(255, 0, 0),    // Red
  pixel.Color(0, 0, 255),    // Blue
  pixel.Color(0, 255, 0),    // Green
  pixel.Color(255, 255, 0),  // Yellow
  pixel.Color(128, 0, 128),  // Purple
  pixel.Color(255, 165, 0)   // Orange
};
 
#define BUTTON_PIN1 4
 
volatile unsigned long lastDebounceTime = 0;
const unsigned long debounceDelay = 50;

// --- Declare button ---
struct Button {
    const uint8_t PIN;
    const int button_num;
    int current_guess_idx;
  };
Button button_one = {BUTTON_PIN1, 1, 0};
 
uint8_t playersGuess[4];
 
static NimBLEServer* pServer;
static NimBLEService* pBoardService;
 
NimBLECharacteristic* pCharacteristic = nullptr;
NimBLECharacteristic* pCharacteristicRead = nullptr;
 
 
bool needBroadcast = false;
bool needShowResult = false;
 
int last_pressed_color = 0;


TaskHandle_t bleTask = nullptr;

// --- Define AI/ML stuff ---
#define ARRAY_SIZE 1296   // 6^4
#define VECTOR_SIZE 4
#define BASE 6

uint8_t possibilities[ARRAY_SIZE][VECTOR_SIZE];
bool active[ARRAY_SIZE];

int currentGuessIdx = 0;
uint8_t turns;
bool gameRunning;

float classifierConfidence[3] = {0, 0, 0}; // [descending, low_numbers, two_pairs] - Model is in different order than style selection
uint8_t dealerStyle; // Randomly generated dealer style
uint8_t currentDealerStyle; // What the ML will recognize as the dealer's style

TaskHandle_t aiTask = nullptr;
TaskHandle_t mlTask = nullptr;

uint8_t* guess = possibilities[currentGuessIdx];

// -------------------------------------------------------------------------
// CORE 1: AI & ML TASKS
// -------------------------------------------------------------------------

// AI & ML Helper Functions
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
    
    Serial.printf("\nDone! Took %lu ms. Best Index: %d\n",
                  static_cast<unsigned long>(millis() - start), bestGuessIdx);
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
// TODO: In tasks, if you access any global stuff, need to use the mutexes
// Task A: Constant ML Inference (Triggered by data)
void mlInferenceTask(void *pvParameters) {
  for(;;) {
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

    // getting back the results
    uint8_t results[2];
    // BaseType_t xHigherPriorityTaskWoken = pdFALSE;
    BaseType_t response = xQueueReceive(resultQueue, results, portMAX_DELAY);
    if (response == pdTRUE) {
      Serial.print("Guess: ");
      for (uint8_t i = 0; i < 4; i++){
          Serial.print(colorChar[guess[i]]);
          Serial.print(" ");
      }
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
    }
    delay(1000);
  }
}

// Task B: AI Guess Making (Triggered by Button)
void aiGuessTask(void *pvParameters) {
  Serial.print("AI Guess Making running on core ");
  Serial.println(xPortGetCoreID());
  for (;;) {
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
    
    // now we preprune all possibilities that do not fit with the found style
    prePrune(currentDealerStyle);
  }
}

// void IRAM_ATTR handleButtonPress() {
//     BaseType_t xHigherPriorityTaskWoken = pdFALSE;
//     if (btnSemaphore != nullptr) {
//         xSemaphoreGiveFromISR(btnSemaphore, &xHigherPriorityTaskWoken);
//     }
//     portYIELD_FROM_ISR(xHigherPriorityTaskWoken);
// }

// -------------------------------------------------------------------------
// CORE 0: BLE & WEB TASK
// Add whatever helper functions you might need
// -------------------------------------------------------------------------
void ARDUINO_ISR_ATTR enter_handler(void* arg) {
  (void)arg;
  BaseType_t xHigherPriorityTaskWoken = pdFALSE;
  unsigned long currentTime = millis();
  if (currentTime - lastDebounceTime > debounceDelay) {
    Serial.println("Submitted");
    needBroadcast = true;
    lastDebounceTime = currentTime;
    guess = possibilities[currentGuessIdx];
    xQueueSendFromISR(guessQueue, guess, &xHigherPriorityTaskWoken);
  }
  portYIELD_FROM_ISR(xHigherPriorityTaskWoken);
}

class ServerCallbacks : public NimBLEServerCallbacks {
  void onConnect(NimBLEServer* pServer, NimBLEConnInfo& connInfo) override {
    Serial.printf("Client address: %s\n", connInfo.getAddress().toString().c_str());
    pServer->updateConnParams(connInfo.getConnHandle(), 24, 48, 0, 180);
  }
 
  void onDisconnect(NimBLEServer* pServer, NimBLEConnInfo& connInfo, int reason) override {
    Serial.printf("Client disconnected - start advertising\n");
    NimBLEDevice::startAdvertising();
  }
 
} serverCallbacks;
 
class CharacteristicCallbacks : public NimBLECharacteristicCallbacks {
  void onRead(NimBLECharacteristic* pCharacteristic, NimBLEConnInfo& connInfo) override {
    Serial.printf("%s : onRead(), value: %s\n",
                  pCharacteristic->getUUID().toString().c_str(),
                  pCharacteristic->getValue().c_str());
  }
 
  void onWrite(NimBLECharacteristic* pCharacteristic, NimBLEConnInfo& connInfo) override {
    const std::string val = pCharacteristic->getValue();
    if (val.size() < 2) return;
    uint8_t resultVal[2] = {static_cast<uint8_t>(val[0]), static_cast<uint8_t>(val[1])};
    Serial.printf("Results: %d | %d \n", resultVal[0], resultVal[1]);
    xQueueSend(resultQueue, resultVal, portMAX_DELAY);
  }
 
  void onStatus(NimBLECharacteristic* pCharacteristic, int code) override {
    Serial.printf("Notification/Indication return code: %d, %s\n", code, NimBLEUtils::returnCodeToString(code));
  }
 
  void onSubscribe(NimBLECharacteristic* pCharacteristic, NimBLEConnInfo& connInfo, uint16_t subValue) override {
    std::string str = "Client ID: ";
    str += connInfo.getConnHandle();
    str += " Address: ";
    str += connInfo.getAddress().toString();
    if (subValue == 0) {
      str += " Unsubscribed to ";
    } else if (subValue == 1) {
      str += " Subscribed to notifications for ";
    } else if (subValue == 2) {
      str += " Subscribed to indications for ";
    } else if (subValue == 3) {
      str += " Subscribed to notifications and indications for ";
    }
    str += std::string(pCharacteristic->getUUID());
 
    Serial.printf("%s\n", str.c_str());
  }
} chrCallbacks;

void bleGameplayTask(void *pvParameters) {
  for(;;) {
    pixel.setPixelColor(0, last_pressed_color);
    pixel.show();
    if (needShowResult) {
      player.printGuess();
      needShowResult = !needShowResult;
    }
  
    if (needBroadcast) {
      
      // pCharacteristic->setValue(playersGuess, sizeof(player.move.playerGuess) - 1);
      xQueueReceive(guessQueue, playersGuess, portMAX_DELAY);
      pCharacteristic->setValue(playersGuess, sizeof(player.move.playerGuess));
      pCharacteristic->notify();
      needBroadcast = !needBroadcast;
      delay(1000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(5000);   // allow serial to attach
  // --- AI & ML Initialization
  Serial.println("SETTING UP");
  dealer.setup();
  dealerStyle = static_cast<uint>(random(0,3));
  startGuessing();
  // TODO: Set-up CodeMaker and CodeBreaker objects 

  // TODO: Initialize Synchronization Stuff,like Semaphores and Mutexes
  btnSemaphore = xSemaphoreCreateBinary();

  // TODO: Initialize your button with an ISR (you will need to configure an ISR with this RTOS)
  NimBLEDevice::init("Player1");
 
  pServer = NimBLEDevice::createServer();
  pServer->setCallbacks(&serverCallbacks);
  pBoardService = pServer->createService("ABCD1234");

  pCharacteristic = pBoardService->createCharacteristic("0001", NIMBLE_PROPERTY::READ | NIMBLE_PROPERTY::NOTIFY);
  pCharacteristicRead = pBoardService->createCharacteristic("0002", NIMBLE_PROPERTY::WRITE);

  pCharacteristicRead->setCallbacks(&chrCallbacks);

  NimBLEAdvertising* pAdvertising = NimBLEDevice::getAdvertising();
  pAdvertising->setName("Mastermind-Player1-Fih");  // TODO: Set a unique name here
  pAdvertising->addServiceUUID("ABCD1234"); // advertise the UUID
 
  pAdvertising->enableScanResponse(true);
  pAdvertising->start();
 
  Serial.printf("Advertising Started\n");
 
  player.setup();
 
  attachInterruptArg(BUTTON_PIN1, enter_handler, &button_one, FALLING); // pull-down
    
    // TODO: Pin Tasks to Cores
    // Core 1: AI and ML (Higher priority for pruning)
    xTaskCreatePinnedToCore(
        mlInferenceTask,        //task function
        "ML Inference Task",    //task name
        10000,                  //stack size (set to 10000 in the notes)
        NULL,                   //input values
        1,                      //priority
        &mlTask,               //address to track task
        1);                     //core num

    xTaskCreatePinnedToCore(
        aiGuessTask,          //task function
        "AI Task",    //task name
        10000,                  //stack size (set to 10000 in the notes)
        NULL,                   //input values
        1,                      //priority
        &aiTask,               //address to track task
        1);                     //core num

    // Core 0: BLE
    xTaskCreatePinnedToCore(
        bleGameplayTask,        //task function
        "BLE Gameplay Task",    //task name
        10000,                  //stack size (set to 10000 in the notes)
        NULL,                   //input values
        1,                      //priority
        &bleTask,               //address to track task
        0);                     //core num
}

void loop() {
    // Empty: Everything is managed by FreeRTOS tasks
    vTaskDelete(NULL); 
}