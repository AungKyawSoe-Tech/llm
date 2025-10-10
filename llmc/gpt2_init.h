#ifndef LLMC_GPT2_INIT_H
#define LLMC_GPT2_INIT_H

/*
 * GPT-2 Parameter Initialization Library (Header-Only)
 *
 * This header-only library provides parameter initialization for GPT-2 models,
 * following the original initialization scheme from OpenAI's GPT-2 implementation.
 *
 * Usage:
 *     #include "llmc/gpt2_init.h"
 *
 *     // Use a predefined config or create your own
 *     GPT2InitConfig config = GPT2Init_124M;
 *
 *     // Allocate and initialize parameters
 *     mt19937_state rng;
 *     manual_seed(&rng, 42);
 *     GPT2InitParameters* params = gpt2_init_allocate_parameters(&config);
 *     gpt2_init_initialize_parameters(params, &rng);
 *
 *     // Use the initialized parameters...
 *
 *     // Clean up
 *     gpt2_init_free_parameters(params);
 */

#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rand.h"

// ============================================================================
// Type definitions (renamed to avoid conflicts with train_gpt2.c)
// ============================================================================

/**
 * GPT-2 Model Configuration (from llmc/gpt2_init/)
 */
typedef struct {
    int n_vocab;         // Vocabulary size (50257)
    int n_vocab_padded;  // Vocabulary size padded to next multiple of 128 (50304)
    int n_ctx;           // Context length (1024)
    int n_embd;          // Embedding dimension
    int n_head;          // Number of attention heads
    int n_layer;         // Number of transformer layers
} GPT2InitConfig;

/**
 * Layer Normalization Parameters
 */
typedef struct {
    float* g;  // Gain (initialized to 1.0)
    float* b;  // Bias (initialized to 0.0)
} GPT2InitLayerNorm;

/**
 * Linear Layer Parameters (weights and biases)
 */
typedef struct {
    float* w;  // Weight matrix
    float* b;  // Bias vector
} GPT2InitLinear;

/**
 * Attention Layer Parameters
 */
typedef struct {
    GPT2InitLinear c_attn;  // Combined QKV projection [n_embd, 3*n_embd]
    GPT2InitLinear c_proj;  // Output projection [n_embd, n_embd]
} GPT2InitAttention;

/**
 * MLP (Feed-Forward) Parameters
 */
typedef struct {
    GPT2InitLinear c_fc;    // Expansion layer [n_embd, 4*n_embd]
    GPT2InitLinear c_proj;  // Projection back [4*n_embd, n_embd]
} GPT2InitMLP;

/**
 * Transformer Block Parameters
 */
typedef struct {
    GPT2InitLayerNorm ln_1;  // Layer norm before attention
    GPT2InitAttention attn;  // Attention layer
    GPT2InitLayerNorm ln_2;  // Layer norm before MLP
    GPT2InitMLP mlp;         // Feed-forward network
} GPT2InitTransformerBlock;

/**
 * Complete GPT-2 Model Parameters
 */
typedef struct {
    GPT2InitConfig config;

    // Embeddings
    float* wte;  // Token embeddings [n_vocab_padded, n_embd]
    float* wpe;  // Position embeddings [n_ctx, n_embd]

    // Transformer blocks
    GPT2InitTransformerBlock* blocks;  // Array of n_layer blocks

    // Final layer norm
    GPT2InitLayerNorm ln_f;
} GPT2InitParameters;

// ============================================================================
// Predefined model configurations
// ============================================================================

static const GPT2InitConfig GPT2Init_124M = {
    .n_vocab = 50257,
    .n_vocab_padded = 50304,
    .n_ctx = 1024,
    .n_embd = 768,
    .n_head = 12,
    .n_layer = 12};

static const GPT2InitConfig GPT2Init_355M = {
    .n_vocab = 50257,
    .n_vocab_padded = 50304,
    .n_ctx = 1024,
    .n_embd = 1024,
    .n_head = 16,
    .n_layer = 24};

static const GPT2InitConfig GPT2Init_774M = {
    .n_vocab = 50257,
    .n_vocab_padded = 50304,
    .n_ctx = 1024,
    .n_embd = 1280,
    .n_head = 20,
    .n_layer = 36};

static const GPT2InitConfig GPT2Init_1558M = {
    .n_vocab = 50257,
    .n_vocab_padded = 50304,
    .n_ctx = 1024,
    .n_embd = 1600,
    .n_head = 25,
    .n_layer = 48};

// ============================================================================
// Parameter initialization utilities
// ============================================================================

/**
 * Initialize a parameter array to a constant value
 */
static inline void gpt2_init_constant(float* param, int size, float value) {
    for (int i = 0; i < size; i++) {
        param[i] = value;
    }
}

/**
 * Initialize a parameter array from a normal distribution
 */
static inline void gpt2_init_random_normal(float* param, int size, float mean, float stddev, mt19937_state* rng_state) {
    normal_(param, size, mean, stddev, rng_state);
}

// ============================================================================
// Memory management
// ============================================================================

/**
 * Allocate memory for all GPT-2 parameters
 */
static inline GPT2InitParameters* gpt2_init_allocate_parameters(const GPT2InitConfig* config) {
    GPT2InitParameters* params = malloc(sizeof(GPT2InitParameters));
    if (!params) return NULL;

    params->config = *config;

    // Allocate embeddings
    params->wte = malloc(config->n_vocab_padded * config->n_embd * sizeof(float));
    params->wpe = malloc(config->n_ctx * config->n_embd * sizeof(float));

    // Allocate transformer blocks
    params->blocks = malloc(config->n_layer * sizeof(GPT2InitTransformerBlock));

    // Allocate parameters for each block
    for (int i = 0; i < config->n_layer; i++) {
        GPT2InitTransformerBlock* block = &params->blocks[i];

        // Layer norm 1
        block->ln_1.g = malloc(config->n_embd * sizeof(float));
        block->ln_1.b = malloc(config->n_embd * sizeof(float));

        // Attention layer
        block->attn.c_attn.w = malloc(config->n_embd * 3 * config->n_embd * sizeof(float));
        block->attn.c_attn.b = malloc(3 * config->n_embd * sizeof(float));
        block->attn.c_proj.w = malloc(config->n_embd * config->n_embd * sizeof(float));
        block->attn.c_proj.b = malloc(config->n_embd * sizeof(float));

        // Layer norm 2
        block->ln_2.g = malloc(config->n_embd * sizeof(float));
        block->ln_2.b = malloc(config->n_embd * sizeof(float));

        // MLP
        block->mlp.c_fc.w = malloc(config->n_embd * 4 * config->n_embd * sizeof(float));
        block->mlp.c_fc.b = malloc(4 * config->n_embd * sizeof(float));
        block->mlp.c_proj.w = malloc(4 * config->n_embd * config->n_embd * sizeof(float));
        block->mlp.c_proj.b = malloc(config->n_embd * sizeof(float));
    }

    // Final layer norm
    params->ln_f.g = malloc(config->n_embd * sizeof(float));
    params->ln_f.b = malloc(config->n_embd * sizeof(float));

    return params;
}

/**
 * Free all allocated memory for GPT-2 parameters
 */
static inline void gpt2_init_free_parameters(GPT2InitParameters* params) {
    if (!params) return;

    free(params->wte);
    free(params->wpe);

    for (int i = 0; i < params->config.n_layer; i++) {
        GPT2InitTransformerBlock* block = &params->blocks[i];

        free(block->ln_1.g);
        free(block->ln_1.b);
        free(block->attn.c_attn.w);
        free(block->attn.c_attn.b);
        free(block->attn.c_proj.w);
        free(block->attn.c_proj.b);
        free(block->ln_2.g);
        free(block->ln_2.b);
        free(block->mlp.c_fc.w);
        free(block->mlp.c_fc.b);
        free(block->mlp.c_proj.w);
        free(block->mlp.c_proj.b);
    }

    free(params->blocks);
    free(params->ln_f.g);
    free(params->ln_f.b);
    free(params);
}

/**
 * Initialize all GPT-2 parameters according to the original initialization scheme
 *
 * Initialization rules (from OpenAI's GPT-2 src/model.py: https://github.com/openai/gpt-2):
 * - Token embeddings (wte): Random normal, stddev=0.02
 * - Position embeddings (wpe): Random normal, stddev=0.01
 * - All weight matrices: Random normal, stddev=0.02
 * - Residual projections (attn.c_proj, mlp.c_proj): Random normal, stddev=0.02/sqrt(2*n_layer)
 * - All bias vectors: Constant 0.0
 * - All layer norm gains (g): Constant 1.0
 * - All layer norm biases (b): Constant 0.0
 */
static inline void gpt2_init_initialize_parameters(GPT2InitParameters* params, mt19937_state* rng_state) {
    const GPT2InitConfig* cfg = &params->config;

    // GPT-2 initialization: residual projections are scaled by 1/sqrt(2*L) for training stability
    float residual_scale = 1.0f / sqrtf(2.0f * cfg->n_layer);

    // Initialize embeddings
    // Token embeddings: random normal (includes padding positions)
    gpt2_init_random_normal(params->wte, cfg->n_vocab_padded * cfg->n_embd, 0.0f, 0.02f, rng_state);
    gpt2_init_random_normal(params->wpe, cfg->n_ctx * cfg->n_embd, 0.0f, 0.01f, rng_state);

    // Initialize each transformer block
    for (int i = 0; i < cfg->n_layer; i++) {
        GPT2InitTransformerBlock* block = &params->blocks[i];

        // Layer norm 1
        gpt2_init_constant(block->ln_1.g, cfg->n_embd, 1.0f);
        gpt2_init_constant(block->ln_1.b, cfg->n_embd, 0.0f);

        // Attention layer - QKV projection
        gpt2_init_random_normal(block->attn.c_attn.w, cfg->n_embd * 3 * cfg->n_embd, 0.0f, 0.02f, rng_state);
        gpt2_init_constant(block->attn.c_attn.b, 3 * cfg->n_embd, 0.0f);

        // Attention layer - output projection (scaled for residual connection)
        gpt2_init_random_normal(block->attn.c_proj.w, cfg->n_embd * cfg->n_embd, 0.0f, 0.02f * residual_scale, rng_state);
        gpt2_init_constant(block->attn.c_proj.b, cfg->n_embd, 0.0f);

        // Layer norm 2
        gpt2_init_constant(block->ln_2.g, cfg->n_embd, 1.0f);
        gpt2_init_constant(block->ln_2.b, cfg->n_embd, 0.0f);

        // MLP - expansion layer
        gpt2_init_random_normal(block->mlp.c_fc.w, cfg->n_embd * 4 * cfg->n_embd, 0.0f, 0.02f, rng_state);
        gpt2_init_constant(block->mlp.c_fc.b, 4 * cfg->n_embd, 0.0f);

        // MLP - projection back (scaled for residual connection)
        gpt2_init_random_normal(block->mlp.c_proj.w, 4 * cfg->n_embd * cfg->n_embd, 0.0f, 0.02f * residual_scale, rng_state);
        gpt2_init_constant(block->mlp.c_proj.b, cfg->n_embd, 0.0f);
    }

    // Final layer norm
    gpt2_init_constant(params->ln_f.g, cfg->n_embd, 1.0f);
    gpt2_init_constant(params->ln_f.b, cfg->n_embd, 0.0f);
}

#endif  // LLMC_GPT2_INIT_H
