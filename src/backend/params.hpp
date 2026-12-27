#ifndef PARAMS
#define PARAMS

#include "config.hpp"
#include "types.hpp"

/**
 * The burnCoef from the aggression level input parameter, which overrides
 * the value in MAIN_WEIGHTS-derived weight sets.
 */
float getAggressionBurnCoef(AggressionLevel aggressionLevel) {
  switch (aggressionLevel) {
  case SAFE:
    return -9;
  case AGGRO:
    return -15;
  case HYPER:
    return -30;
  default:
    return -9;
  }
}

const FastEvalWeights MAIN_WEIGHTS = {/* avgHeightCoef= */ -6,
                                      /* builtOutLeftCoef= */ 1,
                                      /* burnCoef= */ -9,
                                      /* coveredWellCoef= */ -10,
                                      /* col9Coef= */ -3,
                                      /* deathCoef= */ -2000,
                                      /* extremeGapCoef= */ -3,
                                      /* holeCoef= */ -50,
                                      /* holeWeightCoef= */ 0,
                                      /* inaccessibleLeftCoef= */ -30,
                                      /* inaccessibleRightCoef= */ -200,
                                      /* tetrisCoef= */ 50,
                                      /* tetrisReadyCoef= */ 6,
                                      /* surfaceCoef= */ 1,
                                      /* surfaceLeft= */ 0,
                                      /* unableToBurnCoef= */ -0.6};

const FastEvalWeights TEST_WEIGHTS = {/* avgHeightCoef= */ -6,
                                      /* builtOutLeftCoef= */ 1,
                                      /* burnCoef= */ -9,
                                      /* coveredWellCoef= */ -12,
                                      /* col9Coef= */ -3,
                                      /* deathCoef= */ -2000,
                                      /* extremeGapCoef= */ -3,
                                      /* holeCoef= */ -50,
                                      /* holeWeightCoef= */ 0,
                                      /* inaccessibleLeftCoef= */ -30,
                                      /* inaccessibleRightCoef= */ -200,
                                      /* tetrisCoef= */ 50,
                                      /* tetrisReadyCoef= */ 6,
                                      /* surfaceCoef= */ 1,
                                      /* surfaceLeft= */ 0,
                                      /* unableToBurnCoef= */ -0.6};

const FastEvalWeights DIG_WEIGHTS = {MAIN_WEIGHTS.avgHeightCoef,
                                     MAIN_WEIGHTS.builtOutLeftCoef,
                                     /* burnCoef= */ -1,
                                     /* coveredWellCoef= */ -3,
                                     /* col9Coef= */ -1,
                                     MAIN_WEIGHTS.deathCoef,
                                     MAIN_WEIGHTS.extremeGapCoef,
                                     MAIN_WEIGHTS.holeCoef,
                                     /* holeWeightCoef= */ -7,
                                     MAIN_WEIGHTS.inaccessibleLeftCoef,
                                     MAIN_WEIGHTS.inaccessibleRightCoef,
                                     MAIN_WEIGHTS.tetrisCoef,
                                     MAIN_WEIGHTS.tetrisReadyCoef,
                                     MAIN_WEIGHTS.surfaceCoef,
                                     MAIN_WEIGHTS.surfaceLeftCoef,
                                     /* unableToBurnCoef= */ 0};

// set to avgHeight=-20, builtLeft=8 when testing 20hz killscreen linout

const FastEvalWeights LINEOUT_WEIGHTS = {
    /* avgHeightCoef= */ -10,
    /* builtOutLeftCoef= */ 15,
    /* burnCoef= */ 0,
    /* coveredWellCoef= */ 0,
    /* col9Coef= */ 0,
    MAIN_WEIGHTS.deathCoef,
    MAIN_WEIGHTS.extremeGapCoef,
    MAIN_WEIGHTS.holeCoef,
    MAIN_WEIGHTS.holeWeightCoef,
    MAIN_WEIGHTS.inaccessibleLeftCoef,
    MAIN_WEIGHTS.inaccessibleRightCoef,
    MAIN_WEIGHTS.tetrisCoef,
    MAIN_WEIGHTS.tetrisReadyCoef,
    MAIN_WEIGHTS.surfaceCoef,
    /* surfaceLeft= */ 40,
    /* unableToBurnCoef= */ 0,
};

const float KILLSCREEN_PENALTY = -250.0f;

FastEvalWeights getWeights(AiMode mode, bool useTestWeights, AggressionLevel aggressionLevel) {
  FastEvalWeights weights;
  switch (mode) {
  case DIG:
    weights = DIG_WEIGHTS;
    break;
  case LINEOUT:
    weights = LINEOUT_WEIGHTS;
    break;
  case STANDARD:
    weights = useTestWeights ? TEST_WEIGHTS : MAIN_WEIGHTS;
    break;
  default:
    printf("Unknown AI Mode");
    return {};
  }
  // The aggression level parameter overrides the burnCoef of all MAIN_WEIGHTS-derived sets
  if (mode == STANDARD) {
    weights.burnCoef = getAggressionBurnCoef(aggressionLevel);
  }
  return weights;
}

#endif
