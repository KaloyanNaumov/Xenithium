// Xenithium · the catalog's "Trained page selection" settings: the Qwen3.8-27B's trained page selection.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kQsaResidentKeepChoices[] = {{"", "on (default)"}, {"1", "on"}, {"0", "off"}};
constexpr Choice kQsaTrackShortChoices[] = {{"", "on (default)"}, {"1", "on"}, {"0", "off"}};
constexpr Choice kTrainedQsaDecodeMinPosChoices[] = {{"0", "the 8,192-token threshold"}, {"16384"}, {"32768"}};
constexpr Choice kTrainedQsaPrefillMinPosChoices[] = {{"32768"}, {"16384"}, {"65536"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_TRAINED_QSA_DELTA_DIR", .label = "Trained bank folder", .group = Group::trained_select, .kind = Kind::path, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::numerics, .path = PathRole::select_bank,
     .brief = "Turns trained page selection on for the Qwen3.8-27B: the folder of the trained indexer, a small scorer per global-attention layer "
         "(downloaded separately; the int4-baked QSA preset names it). In speculative decoding past 8,192 tokens of context, each layer's scorer "
         "ranks the completed four-token blocks of the past for every new token, and attention reads only the 512 best (plus the token's own "
         "block) instead of the whole context. Layers missing from the bank, short contexts and prompts keep full attention.\n"
         "\n"
         "`empty`  off: full attention, nothing allocated (the default)\n"
         "\n"
         "Gives: + decode speed at long contexts (tens of thousands of tokens and more), more with longer contexts and more streams.\n"
         "Takes: - VRAM for the scorer weights and every slot's block summaries; - replies are no longer identical to full attention (each token "
         "reads part of the past).\n"
         "Needs: the int8-v4 KV cache (its pool a token count or auto), a block drafter (XEN_DRAFTER_MODEL) and a context of 2,049-262,144; the "
         "server refuses to start otherwise. The long-context page selection (XEN_ATTN_SELECT) has no int8-v4 kernel and is not used with it. "
         "Image input is not supported with it.\n"
         "Output: differs from full attention."},
    {.key = "XEN_TRAINED_QSA_TILED_SCORE", .label = "Tiled scoring", .group = Group::trained_select, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .brief = "How the scorer computes the block scores of chain verifier steps. Tiled: one kernel scores a tile of up to 16 rows per stream and 32 "
         "rows per step together, with the same arithmetic order as the untiled scorer; steps outside the tile use the untiled one.\n"
         "\n"
         "`1`  tiled scorer\n"
         "`0`  untiled scorer (the default)\n"
         "\n"
         "Gives (1): + decode speed (a cheaper scoring pass every step).\n"
         "Takes (1): nothing.\n"
         "Note: draft trees with selection (XEN_TRAINED_QSA_TREE) need it.\n"
         "Output: the same."},
    {.key = "XEN_TRAINED_QSA_POOL_FP16", .label = "Block summaries in FP16", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::numerics,
     .brief = "The format of the block summaries the scorer ranks: one 128-value key per completed four-token block, kept for every slot and trained "
         "layer for the whole context. FP16 halves their VRAM; the scores are still computed in FP32 (the summaries are widened first), and the "
         "current query and unfinished blocks stay FP32.\n"
         "\n"
         "`1`  FP16 summaries\n"
         "`0`  FP32 summaries (the default)\n"
         "\n"
         "Gives (1): + half the summaries' VRAM (room for a larger KV pool or more slots); the XMX scorer (XEN_QSA_XMX_SCORE) needs it.\n"
         "Takes (1): - rounding: blocks with nearly equal scores can be picked differently than with FP32.\n"
         "Output: can differ from FP32 summaries."},
    {.key = "XEN_TRAINED_QSA_TREE", .label = "Selection in draft trees", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::numerics,
     .brief = "Lets draft-tree verifier steps (XEN_DRAFTER_TREE) read selectively as well; without it every tree step reads the full context. With it, "
         "each eligible tree segment (a stream with complete history, past 8,192 tokens, at most 16 tree rows) takes the selection, and the other "
         "rows of the step keep full attention.\n"
         "\n"
         "`1`  tree steps select\n"
         "`0`  tree steps read the full context (the default)\n"
         "\n"
         "Gives (1): + decode speed at long contexts whenever the drafter grows trees (the first streams, XEN_DRAFTER_TREE_SEQS).\n"
         "Takes (1): nothing beyond the selection's own cost.\n"
         "Needs: tiled scoring (XEN_TRAINED_QSA_TILED_SCORE 1); the server refuses to start without it.\n"
         "Output: differs from full attention, like every selected step."},
    {.key = "XEN_QSA_XMX_SCORE", .label = "Scoring on XMX", .group = Group::trained_select, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::run_to_run,
     .brief = "Computes the block scores on the cards' matrix engines (XMX, FP16 products) instead of vector FMA. The query is split into two FP16 "
         "halves (high and low part), so the products stay close to FP32 and the 512 picks normally match the vector scorer.\n"
         "\n"
         "`1`  XMX scorer\n"
         "`0`  vector scorer (the default)\n"
         "\n"
         "Gives (1): + decode speed: scoring is the selector's largest cost and becomes several times cheaper.\n"
         "Takes (1): - repeatability: tree and chain steps score with differently rounded methods, so nearly equal blocks can be picked "
         "differently and the same greedy request can return a different reply on another run.\n"
         "Needs: FP16 summaries (XEN_TRAINED_QSA_POOL_FP16 1); without them the vector scorer runs.\n"
         "Output: can differ from run to run."},
    {.key = "XEN_QSA_GATHER", .label = "Read only the selected blocks", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .brief = "How attention reads what the scorer picked. Without it the picks are read as whole 64-token KV pages, with the unpicked blocks masked: "
         "a page with one picked block is still read in full. With it the walk gathers just the picked four-token blocks (16 per entry, from any "
         "pages).\n"
         "\n"
         "`1`  gather the picked blocks\n"
         "`0`  read whole pages (the default)\n"
         "\n"
         "Gives (1): + decode speed: less KV traffic per step, the more so the more scattered the picks.\n"
         "Takes (1): nothing.\n"
         "Output: the same blocks are read; the attention sums run in another order."},
    {.key = "XEN_QSA_RESIDENT_SNAPSHOTS", .label = "Keep selection history in the prefix cache", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::numerics,
     .brief = "The scorer needs each slot's block summaries from token zero. A request resumed from the prefix cache (a follow-up turn) gets its KV "
         "back but not the summaries, and reads the full context for the rest of the request. With this, prefix-cache snapshots remember which "
         "slot's summaries match them, and a turn that resumes in that slot keeps selecting.\n"
         "\n"
         "`1`  keep the history\n"
         "`0`  resumed turns read the full context (the default)\n"
         "\n"
         "Gives (1): + decode speed on multi-turn chats and agents with long histories.\n"
         "Takes (1): nothing beyond the bookkeeping.\n"
         "Needs: the prefix cache (XEN_PREFIX_CACHE 1). Resuming in another slot also needs XEN_QSA_RESIDENT_FORK_COPY.\n"
         "Output: differs from full attention, like every selected step."},
    {.key = "XEN_QSA_RESIDENT_FORK_COPY", .label = "Copy selection history to another slot", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::numerics,
     .brief = "When a prefix-cache snapshot resumes in a different slot than the one that wrote it, also copies its block summaries there, so that "
         "request keeps selecting too. Only for snapshots that end on a 64-token page boundary and carry no rotary offset; the others resume with "
         "full attention.\n"
         "\n"
         "`1`  copy the summaries\n"
         "`0`  only the writing slot keeps selecting (the default)\n"
         "\n"
         "Gives (1): + decode speed when a follow-up turn lands in another slot.\n"
         "Takes (1): - a copy of the summaries on the card at each such resume.\n"
         "Needs: XEN_QSA_RESIDENT_SNAPSHOTS 1.\n"
         "Output: differs from full attention, like every selected step."},
    {.key = "XEN_QSA_RESIDENT_KEEP", .label = "Keep selection history after a cancel", .group = Group::trained_select, .kind = Kind::choice,
     .bounds = {.choices = kQsaResidentKeepChoices, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .output = Output::numerics,
     .brief = "A prompt call cancelled or preempted between its parts, and a resume from a snapshot without summaries, drop the summaries' proof of "
         "the slot's snapshots. With this only the snapshots above the position the slot writes from lose it; below it nothing was written, so "
         "they still hold.\n"
         "\n"
         "`1`  keep the snapshots below (the default)\n"
         "`0`  drop them all\n"
         "\n"
         "Gives (1): + decode speed after a cancel, instead of reading the full context for the rest of the conversation.\n"
         "Takes (1): nothing.\n"
         "Needs: XEN_QSA_RESIDENT_SNAPSHOTS 1.\n"
         "Output: differs from full attention, like every selected step.",
     .docs = "A prompt call cancelled or preempted between its parts, and a resume from a snapshot without summaries, used to drop the summaries' "
        "proof of every snapshot of the slot. Now only the snapshots above the position the slot writes from lose it; below it nothing was "
        "written, so they still hold.<br><br>`1`  keep the snapshots below (the default)<br>`0`  drop them all<br><br>Gives (1): + decode speed "
        "after a cancel, instead of reading the full context for the rest of the conversation.<br>Takes (1): nothing.<br>Needs: "
        "XEN_QSA_RESIDENT_SNAPSHOTS 1.<br>Output: differs from full attention, like every selected step."},
    {.key = "XEN_QSA_TRACK_SHORT", .label = "Selection history for short prompts", .group = Group::trained_select, .kind = Kind::choice,
     .bounds = {.choices = kQsaTrackShortChoices, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .output = Output::numerics,
     .brief = "A new prompt of any length starts the scorer's block summaries at token zero. Without it only prompts past 8,192 tokens do, and a "
         "conversation that started shorter reads the full context at any length later.\n"
         "\n"
         "`1`  every new prompt (the default)\n"
         "`0`  only prompts past 8,192 tokens\n"
         "\n"
         "Gives (1): + decode speed once a conversation that started short grows past 8,192 tokens.\n"
         "Takes (1): - the summaries are built for short prompts too. Reading below 8,192 tokens stays the full context.\n"
         "Output: differs from full attention past 8,192 tokens, like every selected step.",
     .docs = "A new prompt of any length starts the scorer's block summaries at token zero (before, only prompts past 8,192 tokens did). A "
        "conversation that started shorter had no summaries and read the full context at any length later.<br><br>`1`  every new prompt (the "
        "default)<br>`0`  only prompts past 8,192 tokens<br><br>Gives (1): + decode speed once a conversation that started short grows past "
        "8,192 tokens.<br>Takes (1): - the summaries are built for short prompts too. Reading below 8,192 tokens stays the full "
        "context.<br>Output: differs from full attention past 8,192 tokens, like every selected step."},
    {.key = "XEN_TRAINED_QSA_DECODE_MIN_POS", .label = "Selection starts at position", .group = Group::trained_select, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kTrainedQsaDecodeMinPosChoices, .empty_ok = true}, .unit = "tokens", .delivery = Delivery::environment,
     .needs = {Capability::trained_select},
     .brief = "The context position below which every step reads the full context, on top of the fixed 8,192-token threshold (the higher of the two "
         "applies).\n"
         "\n"
         "`0`  the 8,192-token threshold alone (the default)\n"
         "\n"
         "Higher: + full-attention output further into the context; - the selection's speed starts later.\n"
         "A value past the context: every step reads the full context with the bank loaded (a comparison run).\n"
         "Output: the same as full attention below the position."},
    {.key = "XEN_TRAINED_QSA_PREFILL_XMX", .label = "Selected prompt reading (XMX)", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::numerics,
     .brief = "Reads long prompts selectively too. Past XEN_TRAINED_QSA_PREFILL_MIN_POS, every prompt chunk's queries are scored on XMX (BF16) against "
         "the completed blocks, and each query reads only its 512 best blocks instead of the whole prefix.\n"
         "\n"
         "`1`  selected prompt reading\n"
         "`0`  full prompt attention, or the long-prompt page selection (the default)\n"
         "\n"
         "Gives (1): + prompt reading speed on very long prompts.\n"
         "Takes (1): - the prompt is read differently from full attention (BF16 scores, part of the prefix); - VRAM for its workspace.\n"
         "Needs: the full bank (XEN_TRAINED_QSA_DELTA_DIR), one slot (four with XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG), the int8-fast prompt "
         "attention and no prompt slicing. It stays off while the long-prompt page selection (XEN_PREFILL_SELECT) is on, which reads long prompts "
         "faster.\n"
         "Output: differs from full attention."},
    {.key = "XEN_TRAINED_QSA_PREFILL_MIN_POS", .label = "Selected prompt reading from", .group = Group::trained_select, .kind = Kind::integer,
     .bounds = {.lo = 2112, .multiple_of = 64, .choices = kTrainedQsaPrefillMinPosChoices, .empty_ok = true}, .unit = "tokens",
     .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .brief = "The prompt position from which the selected prompt reading starts; earlier chunks read the full prefix. A multiple of 64, at least "
         "2,112 and below the context.\n"
         "\n"
         "`empty`  32,768 (the default)\n"
         "\n"
         "Lower: + more of the prompt read selectively (faster); - more of it read differently from full attention.\n"
         "Needs: XEN_TRAINED_QSA_PREFILL_XMX 1; the server refuses it otherwise."},
    {.key = "XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG", .label = "Selected prompt reading with 4 slots", .group = Group::trained_select,
     .kind = Kind::toggle, .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .output = Output::numerics,
     .brief = "Allows the selected prompt reading on a server with four slots (XEN_SLOTS 4) instead of one. Prompt calls that carry one prompt read it "
         "selectively; calls that merge several prompts read the full prefix unless XEN_TRAINED_QSA_PREFILL_MERGED is on.\n"
         "\n"
         "`1`  allowed with four slots\n"
         "`0`  one slot only (the default)\n"
         "\n"
         "Gives (1): + the selected prompt reading for up to four users.\n"
         "Needs: XEN_SLOTS 4 and XEN_TRAINED_QSA_PREFILL_XMX 1; the server refuses it otherwise.\n"
         "Output: differs from full attention."},
    {.key = "XEN_TRAINED_QSA_PREFILL_MERGED", .label = "Selected reading in merged prompt calls", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select}, .output = Output::numerics,
     .brief = "Gives each prompt of a merged prompt call (several prompts read in one call) its own selection, instead of reading the full prefix for "
         "all of them.\n"
         "\n"
         "`1`  merged calls select per prompt\n"
         "`0`  merged calls read the full prefix (the default)\n"
         "\n"
         "Gives (1): + prompt reading speed when several long prompts arrive together.\n"
         "Needs: XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG 1; the server refuses it otherwise.\n"
         "Output: differs from full attention."},
    {.key = "XEN_PF_SUBTILE_SKIP", .label = "Skip unpicked prompt subtiles", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .brief = "In the selected prompt reading, skips the parts of each 40-row attention group that picked nothing from a page, instead of computing "
         "them and masking the result.\n"
         "\n"
         "`1`  skip them\n"
         "`0`  compute and mask (the default)\n"
         "\n"
         "Gives (1): + prompt reading speed.\n"
         "Takes (1): - a small table in VRAM.\n"
         "Needs: XEN_TRAINED_QSA_PREFILL_XMX 1 with the native 40-row groups.\n"
         "Output: the same."},
    {.key = "XEN_TRAINED_QSA_SHARE_SCRATCH", .label = "Shared selector scratch", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .brief = "The selector's work buffers (projections, scores, candidates) each have their own VRAM by default. This lays them over one another, "
         "sized for the largest stage at a time.\n"
         "\n"
         "`1`  one shared buffer\n"
         "`0`  separate buffers (the default)\n"
         "\n"
         "Gives (1): + VRAM headroom (room for a larger KV pool or another slot).\n"
         "Takes (1): nothing.\n"
         "Output: the same."},
    {.key = "XEN_TRAINED_QSA_STREAM_PROJECTION", .label = "Scorer weights in host memory", .group = Group::trained_select, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .brief = "Keeps the scorer's projection weights (three matrices per trained layer) in pinned host memory and copies a layer's matrices to the "
         "card when that layer runs, instead of holding all of them on every card.\n"
         "\n"
         "`1`  copy from the host as needed\n"
         "`0`  all weights in VRAM (the default)\n"
         "\n"
         "Gives (1): + VRAM headroom: the weights of every trained layer but one.\n"
         "Takes (1): - decode and prompt speed (a host-to-card copy for each trained layer of every step); - pinned host RAM.\n"
         "Output: the same."},
};

}  // namespace

std::span<const Setting> trained_select() { return kEntries; }

}  // namespace xenithium::settings::entries
