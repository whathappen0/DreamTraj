"""Fixed settings of the released model.  The Reader checkpoints were trained with exactly these values;
changing any of them changes the features the Reader sees."""

# Video model input: Wan2.2-I2V-A14B at 832x480, 49 frames (13 latent frames).
WIDTH, HEIGHT = 832, 480
NUM_FRAMES = 49
# Video frame represented by each of the 13 latent frames = the frames of the 13 predicted poses.
KEYFRAMES = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45)
FPS = 16

# Sampling schedule.  The latents are read once, at READ_STEP, and sampling stops there.
SAMPLE_STEPS = 40
READ_STEP = 16
GUIDANCE = 3.5
SHIFT = 5.0
EXPERT_BOUNDARY = 900.0          # timesteps >= boundary use the high-noise expert
REUSE_VELOCITY = True            # reuse the guided velocity on every other step

# What is read from the low-noise expert at READ_STEP.
TRACK_BLOCK, TRACK_HEAD = 28, 32  # query-key attention of this (block, head) tracks the object
TRACK_TEMPERATURE = 0.02
HIDDEN_BLOCKS = (0, 19, 39)       # hidden states of these blocks are pooled per latent frame
POOL_CELLS = 4                    # 4 x 4 spatial cells

# Object localisation in the input image.
QUERY_STRIDE = 8                  # query points on a stride-8 grid of the model-resolution image
DETECTION_THRESHOLD = 0.25

# Reader.
READER_STEPS = 20                 # Euler steps of the flow-matching sampler
PCA_DIM = 128

# Wan's default negative prompt.
NEGATIVE_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
                   "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
                   "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
