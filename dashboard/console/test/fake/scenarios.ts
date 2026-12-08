/** The bench's scenarios as GET /api/bench/options lists them (tools/bench/scenarios/*.cpp). */
import type { BenchScenarioOption } from '../../src/lib/api/types.ts';

export const scenarios: BenchScenarioOption[] = [
  {
    id: 'decode',
    title: 'Single-stream decode by category (sampled)',
    about:
      "One request at a time over short prompts of eight kinds of output (chat, code, reasoning, maths, prose, JSON, edits, summaries), each kind both written from scratch and made from given input, replies ending where the model ends them: decode tok/s, TTFT and tokens per streamed update per category, and the rate of a mix of them: the usual public benchmarks' code-led weighting by default, and a coding agent's measured output beside it.",
    params: [
      {
        key: 'categories',
        default: '',
        about: 'categories to run, comma separated; empty = all',
        form: 'text',
        whole: false,
      },
      {
        key: 'passes',
        default: '2',
        about: 'times every prompt is sent (seven prompts per category: 14 samples each)',
        form: 'number',
        whole: true,
      },
      {
        key: 'warmup',
        default: '3',
        about:
          "requests of each category sent first and not counted (the server's first-use costs for that kind of output)",
        form: 'number',
        whole: true,
      },
      {
        key: 'weights',
        default: 'benchmark',
        about:
          "the headline's mix of categories: benchmark (the usual public benchmarks' code-led shares, a plain weighted mean), agentic (a coding agent's measured output, the rate it comes out at), even, or category:share,... (shares of generated tokens); benchmark and agentic are reported either way",
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'concurrency',
    title: 'Concurrent streams (closed loop, sampled)',
    about:
      "N requests in flight at once over the short prompts: tok/s of all streams together, tok/s per request, and the TTFT's median and worst case.",
    params: [
      {
        key: 'levels',
        default: '1,2,4,8,16',
        about: 'requests in flight at once',
        form: 'numbers',
        whole: true,
      },
      {
        key: 'requests',
        default: '32',
        about: 'requests per level (at least four per stream are sent)',
        form: 'number',
        whole: true,
      },
      {
        key: 'warmup',
        default: '2',
        about: 'requests sent first and not counted',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'prefill',
    title: 'Prompt processing by depth (prefix cache defeated)',
    about:
      'New prompts of 2K to 250K tokens of real text: time to the first token and prompt tokens per second at each depth.',
    params: [
      {
        key: 'depths',
        default: '2000,8000,32000,64000,128000,250000',
        about: "prompt lengths in tokens (those past the endpoint's context are skipped)",
        form: 'numbers',
        whole: true,
      },
      {
        key: 'kinds',
        default: 'code',
        about: 'corpus kinds to read (code, prose)',
        form: 'text',
        whole: false,
      },
      {
        key: 'runs',
        default: '2',
        about: 'prompts per depth (each starts at another file of the corpus)',
        form: 'number',
        whole: true,
      },
      {
        key: 'warmup',
        default: '2',
        about:
          'prompts per depth sent first and not counted (the first long prompt at a depth pays one-time costs)',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '16',
        about: 'tokens generated after the prompt',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'deep-decode',
    title: 'Decode at depth (the document sent once, then prefix-cache hits)',
    about:
      'Decode tok/s with 32K to 250K tokens of context, the cold TTFT of the document and the TTFT when the same document is sent again.',
    params: [
      {
        key: 'depths',
        default: '32000,109000,250000',
        about: "context lengths in tokens (those past the endpoint's context are skipped)",
        form: 'numbers',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind of the document',
        form: 'text',
        whole: false,
      },
      {
        key: 'repeats',
        default: '2',
        about: 'requests on the same document after the first',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '400',
        about: 'tokens generated per request',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'turns',
    title: 'Agent session (the conversation re-sent every turn)',
    about:
      "A growing conversation over a 16K-token document: TTFT and prompt tokens per turn - the prefix cache's case.",
    params: [
      {
        key: 'start_tokens',
        default: '16000',
        about: "the first turn's document, in tokens",
        form: 'number',
        whole: true,
      },
      {
        key: 'turns',
        default: '6',
        about: 'turns of the session',
        form: 'number',
        whole: true,
      },
      {
        key: 'turn_tokens',
        default: '800',
        about: 'new text the user adds per later turn (a tool result), in tokens',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '200',
        about: 'tokens generated per turn',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'burst',
    title: 'Burst on one shared document',
    about:
      'N requests at once on the same 32K-token document with different questions: time until all are answered, against one request alone.',
    params: [
      {
        key: 'depth',
        default: '32000',
        about: 'the shared document, in tokens',
        form: 'number',
        whole: true,
      },
      {
        key: 'requests',
        default: '4',
        about: 'requests sent at once',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '64',
        about: 'tokens generated per request',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'late-arrival',
    title: 'A long prompt arriving beside running streams',
    about:
      "A 32K-token prompt sent while 4 or 8 streams generate: its TTFT, and the running streams' longest pause and token rate meanwhile.",
    params: [
      {
        key: 'streams',
        default: '4,8',
        about: 'requests already generating when the long prompt arrives',
        form: 'numbers',
        whole: true,
      },
      {
        key: 'depth',
        default: '32000',
        about: 'the late prompt, in tokens',
        form: 'number',
        whole: true,
      },
      {
        key: 'after_s',
        default: '1.5',
        about: 'seconds after the streams start at which it is sent',
        form: 'number',
        whole: false,
      },
      {
        key: 'stream_tokens',
        default: '2000',
        about: "tokens each stream generates (long enough to outlast the late prompt's processing)",
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '16',
        about: 'tokens the late request generates',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind of the late prompt',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'mixed',
    title: 'A long-context stream beside short streams',
    about:
      'One stream at 64K tokens of context generating with three short streams: decode tok/s of each class in the same steps.',
    params: [
      {
        key: 'depth',
        default: '64000',
        about: "the long stream's document, in tokens",
        form: 'number',
        whole: true,
      },
      {
        key: 'short_streams',
        default: '3',
        about: 'short streams beside it',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '400',
        about: 'tokens every stream generates',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind of the document',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'needle',
    title: 'A fact stated once in a long document (found = 1)',
    about:
      'A passphrase sentence at 35 % of a 32K to 250K-token document, asked for at the end: found or not. The check for lossy long-context settings.',
    params: [
      {
        key: 'depths',
        default: '32000,128000,250000',
        about: "document lengths in tokens (those past the endpoint's context are skipped)",
        form: 'numbers',
        whole: true,
      },
      {
        key: 'position_pct',
        default: '35',
        about: 'where in the document the sentence stands, in percent of its length',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind of the document',
        form: 'text',
        whole: false,
      },
      {
        key: 'reply_tokens',
        default: '48',
        about: 'tokens allowed for the answer',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'repeat',
    title: 'The same request again (identical = 1)',
    about:
      'One request sent three times, greedy and sampled with a seed, and a 16K-token document computed once and then continued from the prefix cache: are the replies identical?',
    params: [
      {
        key: 'repeats',
        default: '3',
        about: 'times each request is sent',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '200',
        about: 'tokens generated per request',
        form: 'number',
        whole: true,
      },
      {
        key: 'cache_depth',
        default: '16000',
        about: 'document length in tokens for the prefix-cache case (0 = leave it out)',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind of that document',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'structured',
    title: 'JSON-schema constrained output',
    about:
      "A reply constrained to a JSON schema: decode tok/s, TTFT, and whether the reply parses as the schema's object.",
    params: [
      {
        key: 'passes',
        default: '3',
        about: 'requests sent',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '800',
        about: 'the most tokens a reply may take (the object needs about 250)',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'arrivals',
    title: 'Open-loop load (Poisson arrivals, sampled)',
    about:
      'Requests arriving at 0.5 to 2 per second with random gaps, answered or not: TTFT and latency per rate, the tokens per second served, and the most requests in flight.',
    params: [
      {
        key: 'rates',
        default: '0.5,1,2',
        about: 'arrivals per second',
        form: 'numbers',
        whole: false,
      },
      {
        key: 'requests',
        default: '32',
        about: 'requests per rate',
        form: 'number',
        whole: true,
      },
      {
        key: 'warmup',
        default: '2',
        about: 'requests sent first and not counted',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'vision',
    title: 'Image input by picture size',
    about:
      'A generated picture of coloured squares with a question about one of them, at 448 to 1,344 pixels: TTFT, the prompt tokens an image costs, and whether the colour was named.',
    params: [
      {
        key: 'sizes',
        default: '448,896,1344',
        about: 'picture sides in pixels (the endpoint may scale a large one down)',
        form: 'numbers',
        whole: true,
      },
      {
        key: 'images',
        default: '1',
        about: 'pictures per request (the question is about the last one)',
        form: 'number',
        whole: true,
      },
      {
        key: 'passes',
        default: '3',
        about: 'requests per size',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '16',
        about: 'tokens allowed for the answer',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'quality',
    title: 'Answer quality (greedy, one checkable answer per question)',
    about:
      'Thirty questions with one right answer in five categories, and four on facts planted across an 8K-token document: the share answered correctly.',
    params: [
      {
        key: 'reply_tokens',
        default: '1500',
        about:
          'the most tokens an answer may take; replies end on their own, so this only bounds a runaway one',
        form: 'number',
        whole: true,
      },
      {
        key: 'context_tokens',
        default: '8000',
        about:
          'length in tokens of the document the long-context questions are asked on (0 = leave them out)',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'prose',
        about: 'corpus kind of that document',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'finance',
    title: 'Financial statements (greedy, one checkable answer per question)',
    about:
      'Seventeen questions on the income statement, balance sheet and cash flow statement of one company: margins, ratios, reconciling totals and a figure as JSON. The share answered correctly.',
    params: [
      {
        key: 'reply_tokens',
        default: '1500',
        about:
          'the most tokens an answer may take; replies end on their own, so this only bounds a runaway one',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'long-agents',
    title: 'Agents at work on long contexts (a document each, then tasks of every kind)',
    about:
      "1, 2 and 4 agents, each reading its own long document at once (sized so that four fill three quarters of the endpoint's KV pool) and then producing 10K tokens over maths, code, edits and the other kinds of output on that context: the prompt rate of the simultaneous reads, decode tok/s per request and of all agents, and the TTFT of turns that re-send the conversation.",
    params: [
      {
        key: 'agents',
        default: '1,2,4',
        about:
          'agents working at once (each holds its own document: the endpoint needs room for all of them)',
        form: 'numbers',
        whole: true,
      },
      {
        key: 'depth',
        default: 'auto',
        about: "each agent's document in tokens; auto = sized from pool_pct",
        form: 'text',
        whole: false,
      },
      {
        key: 'pool_pct',
        default: '75',
        about:
          "with depth auto: the share of the endpoint's KV pool that the most agents' contexts fill together, in percent",
        form: 'number',
        whole: false,
      },
      {
        key: 'produce_tokens',
        default: '10000',
        about: 'tokens each agent generates over its tasks',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind of the documents',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'prefill-decode',
    title: 'One agent reading a long prompt while others generate',
    about:
      "A 64K-token prompt read alone, then read while three agents generate on 32K-token contexts of their own: the prompt's rate against alone, the agents' token rate against just before, and their longest pause.",
    params: [
      {
        key: 'decoders',
        default: '3',
        about: 'agents generating while the prompt is read',
        form: 'number',
        whole: true,
      },
      {
        key: 'depth',
        default: '64000',
        about: 'the prompt that is read, in tokens',
        form: 'number',
        whole: true,
      },
      {
        key: 'decoder_depth',
        default: '32000',
        about: 'the context each generating agent holds, in tokens (0 = none)',
        form: 'number',
        whole: true,
      },
      {
        key: 'after_s',
        default: '4',
        about:
          'seconds the agents generate before the prompt is sent: their rate alone is taken from this time',
        form: 'number',
        whole: false,
      },
      {
        key: 'stream_tokens',
        default: '8000',
        about: "tokens each agent generates (long enough to outlast the prompt's processing)",
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '16',
        about: 'tokens generated after the prompt',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'code',
        about: 'corpus kind of the prompt and the contexts',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'chat-sessions',
    title: 'Chat users with pauses, against a latency target (sampled)',
    about:
      '4, 8 and 16 users each holding a conversation of four turns, re-sent every turn, with random pauses to read and type: the TTFT and reading speed of every turn, the share of turns within the target (first token in 2 s, 20 tok/s), and the tokens per second of all replies and of those within it (goodput).',
    params: [
      {
        key: 'users',
        default: '4,8,16',
        about: 'users chatting at once',
        form: 'numbers',
        whole: true,
      },
      {
        key: 'turns',
        default: '4',
        about: "turns of every user's conversation",
        form: 'number',
        whole: true,
      },
      {
        key: 'think_s',
        default: '3',
        about: "mean pause between a reply and the user's next turn, in seconds (drawn at random)",
        form: 'number',
        whole: false,
      },
      {
        key: 'reply_tokens',
        default: '300',
        about: 'tokens per reply',
        form: 'number',
        whole: true,
      },
      {
        key: 'slo_ttft_ms',
        default: '2000',
        about: "the target: a turn's first token within this many ms ...",
        form: 'number',
        whole: false,
      },
      {
        key: 'slo_tps',
        default: '20',
        about: '... and its reply at least this fast, in tok/s',
        form: 'number',
        whole: false,
      },
      {
        key: 'slo_pct',
        default: '90',
        about: 'a number of users is carried when at least this share of turns met the target, in percent',
        form: 'number',
        whole: false,
      },
    ],
  },
  {
    id: 'rag',
    title: 'Answers from retrieved passages (RAG) under load',
    about:
      '1, 4 and 8 users at once asking questions over eight retrieved passages (about 6,400 tokens, other ones every time) under shared instructions: TTFT and request latency, the prompt tokens read per second by all requests together, and whether each answer holds the fact one passage planted.',
    params: [
      {
        key: 'concurrency',
        default: '1,4,8',
        about: 'requests in flight at once (closed loop)',
        form: 'numbers',
        whole: true,
      },
      {
        key: 'requests',
        default: '16',
        about: 'requests per level (at least two per stream are sent)',
        form: 'number',
        whole: true,
      },
      {
        key: 'passages',
        default: '8',
        about: 'retrieved passages per prompt',
        form: 'number',
        whole: true,
      },
      {
        key: 'passage_tokens',
        default: '800',
        about: 'tokens per passage',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '160',
        about: 'the most tokens an answer may take',
        form: 'number',
        whole: true,
      },
      {
        key: 'kind',
        default: 'prose',
        about: 'corpus kind the passages are cut from',
        form: 'text',
        whole: false,
      },
    ],
  },
  {
    id: 'autocomplete',
    title: 'Editor autocomplete (greedy, overtaken requests abandoned)',
    about:
      "1 and 4 developers typing in 2,000-token files: every completion is preceded by requests the typing overtakes and abandons, each prompt a few characters longer than the last. The completion's whole latency and TTFT, and the prompt tokens the prefix cache served.",
    params: [
      {
        key: 'developers',
        default: '1,4',
        about: 'developers typing at once, each in a file of their own',
        form: 'numbers',
        whole: true,
      },
      {
        key: 'completions',
        default: '8',
        about: 'completions every developer waits for',
        form: 'number',
        whole: true,
      },
      {
        key: 'abandoned',
        default: '2',
        about: 'requests overtaken by typing (abandoned) before each completion',
        form: 'number',
        whole: true,
      },
      {
        key: 'abandon_ms',
        default: '150',
        about: 'how long an overtaken request runs before the next keystroke abandons it, in ms',
        form: 'number',
        whole: false,
      },
      {
        key: 'prefix_tokens',
        default: '2000',
        about: 'the file up to the cursor when the developer starts, in tokens',
        form: 'number',
        whole: true,
      },
      {
        key: 'step_chars',
        default: '48',
        about: 'characters typed between two requests',
        form: 'number',
        whole: true,
      },
      {
        key: 'reply_tokens',
        default: '48',
        about: 'the most tokens a completion may take',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'tool-calls',
    title: "An agent's tool calls (function calling, greedy)",
    about:
      "Tasks that need one of five tools (or none), the tools sent as an agent sends them: whether the right function was called with arguments that hold the task's values, the time until the call is complete, and whether the answer after the tool's result uses it.",
    params: [
      {
        key: 'tasks',
        default: '',
        about:
          'tasks to run, comma separated (read-file, search-code, run-tests, weather, ticket, no-tool); empty = all',
        form: 'text',
        whole: false,
      },
      {
        key: 'reply_tokens',
        default: '512',
        about: 'the most tokens a reply may take',
        form: 'number',
        whole: true,
      },
    ],
  },
  {
    id: 'long-reply',
    title: 'One long reply, stretch by stretch (sampled)',
    about:
      "A reply of 8K tokens (a whole source file) cut into eight stretches: the decode step, the decode rate and the longest pause in each, so a slowdown as the reply's own context grows, or stalls, show where they happen.",
    params: [
      {
        key: 'reply_tokens',
        default: '8192',
        about: 'tokens of the reply (with --reply-length natural, the most it may take)',
        form: 'number',
        whole: true,
      },
      {
        key: 'stretches',
        default: '8',
        about: 'stretches of equal length the reply is cut into',
        form: 'number',
        whole: true,
      },
      {
        key: 'passes',
        default: '1',
        about: 'replies asked for (each with its own seed)',
        form: 'number',
        whole: true,
      },
    ],
  },
];
