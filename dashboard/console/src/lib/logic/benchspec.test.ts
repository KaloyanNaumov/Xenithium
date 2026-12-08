import { describe, expect, it } from 'vitest';
import type { BenchScenarioOption, ScenarioBenchSpec, SimpleBenchSpec } from '../api/types.ts';
import * as s from './benchspec.ts';

const spec: SimpleBenchSpec = {
  corpus_id: 'code-docs',
  streams: [1, 4, 16],
  prompt_tokens: 2048,
  output_tokens: 256,
  depths_tokens: [8192, 131072],
  repeats: 3,
};

/** Two scenarios as GET /api/bench/options lists them. */
const scenarios: BenchScenarioOption[] = [
  {
    id: 'decode',
    title: 'Single-stream decode by category (sampled)',
    about: 'One request at a time.',
    params: [
      { key: 'categories', default: '', about: 'categories to run; empty = all', form: 'text', whole: false },
      { key: 'passes', default: '2', about: 'times every prompt is sent', form: 'number', whole: true },
    ],
  },
  {
    id: 'prefill',
    title: 'Prompt processing by depth (prefix cache defeated)',
    about: 'New prompts of 2K to 250K tokens.',
    params: [
      {
        key: 'depths',
        default: '2000,8000,32000',
        about: 'prompt lengths in tokens',
        form: 'numbers',
        whole: true,
      },
      { key: 'kinds', default: 'code', about: 'corpus kinds to read', form: 'text', whole: false },
    ],
  },
];

const chosen: ScenarioBenchSpec = {
  corpus_id: 'code-docs',
  steps: [
    { scenario: 'decode', params: { passes: '1' } },
    { scenario: 'prefill', params: { depths: '1000,4000' } },
  ],
};

describe('reading numbers', () => {
  it('knows K, M and grouped digits', () => {
    expect(s.parseTokens('8K')).toBe(8192);
    expect(s.parseTokens('1m')).toBe(1048576);
    expect(s.parseTokens('0.5K')).toBe(512);
    expect(s.parseTokens('300')).toBe(300);
    for (const bad of ['', '0', '-1', 'x', '1.5', '8KB']) expect(s.parseTokens(bad)).toBeNull();
  });
  it('reads lists in any order, once each', () => {
    expect(s.parseList('16, 1 4;4')).toEqual([1, 4, 16]);
    expect(s.parseList('8K, 32,768, 1M')).toEqual([8192, 32768, 1048576]);
    expect(s.parseList('')).toEqual([]);
    expect(s.parseList('1, two')).toBeNull();
  });
  it('keeps short lists apart from grouped digits', () => {
    expect(s.parseList('1,2,4,8')).toEqual([1, 2, 4, 8]);
    expect(s.parseList('1,16')).toEqual([1, 16]);
    expect(s.parseList('1,128', false)).toEqual([1, 128]);
  });
  it('reads back what it writes', () => {
    const list = [300, 8192, 524288, 1048576];
    expect(s.writeList(list)).toBe('300, 8K, 512K, 1M');
    expect(s.parseList(s.writeList(list))).toEqual(list);
    expect(s.parseList(s.writeCounts([1, 2, 1024]))).toEqual([1, 2, 1024]);
  });
});

describe('a benchmark preset', () => {
  it('survives editing unchanged', () => {
    expect(s.readDraft(s.toDraft('Mine', spec), null)).toEqual({ spec, errors: {} });
  });
  it('says what is wrong, field by field', () => {
    const { spec: none, errors } = s.readDraft(
      { name: ' ', corpus_id: '', streams: '', prompt: 'x', output: '4', depths: 'deep', repeats: '0' },
      null,
    );
    expect(none).toBeNull();
    expect(Object.keys(errors).sort()).toEqual([
      'corpus_id',
      'depths',
      'name',
      'output',
      'prompt',
      'repeats',
      'streams',
    ]);
  });
  it('leaves out depths when there are none', () => {
    const r = s.readDraft({ ...s.toDraft('Mine', spec), depths: '' }, null);
    expect(r.spec?.depths_tokens).toEqual([]);
    expect(s.phases(r.spec!)).toEqual(['Decode', 'Concurrency sweep']);
  });
  it("checks the model's context limit", () => {
    const r = s.readDraft({ ...s.toDraft('Mine', spec), depths: '8K, 512K' }, 262144);
    expect(r.errors.depths).toBe('524,288 is more than this model supports (262,144).');
    expect(s.cannotRun({ ...spec, depths_tokens: [524288] }, 262144)).toContain('524,288');
    expect(s.cannotRun(spec, 262144)).toBeNull();
    expect(s.readDraft({ ...s.toDraft('Mine', spec), prompt: '256K' }, 262144).errors.prompt).toContain(
      '256-token reply',
    );
  });
  it('names its phases and itself', () => {
    expect(s.phases({ ...spec, streams: [1], depths_tokens: [] })).toEqual(['Decode']);
    expect(s.specText(spec)).toBe(
      '1 to 16 streams · 2K prompts, 256-token replies · depths 8K, 128K · 3 repeats',
    );
    expect(s.specText({ ...spec, streams: [1], depths_tokens: [], repeats: 1 })).toBe(
      '1 stream · 2K prompts, 256-token replies · 1 repeat',
    );
  });
  it('says what it takes, and what it cannot estimate', () => {
    expect(s.estimateText(6, [])).toMatch(/^Takes ~\s?6 min\.$/);
    expect(s.estimateText(6, ['needle', 'quality'])).toMatch(
      /^Takes ~\s?6 min and the time of needle, quality \(not estimated\)\.$/,
    );
  });
});

describe('a preset of chosen scenarios', () => {
  it('survives editing unchanged, on the bench prompts or on documents', () => {
    expect(s.readScenarioDraft(s.toScenarioDraft('Mine', chosen), scenarios).spec).toEqual(chosen);
    const documents = { ...chosen, prompt_tokens: 4096, output_tokens: 128 };
    expect(s.readScenarioDraft(s.toScenarioDraft('Mine', documents), scenarios).spec).toEqual(documents);
  });
  it('checks values by the form their default is written in', () => {
    const [categories, passes] = scenarios[0]!.params;
    const depths = scenarios[1]!.params[0]!;
    expect(s.valueError(passes!, '')).toBeNull();
    expect(s.valueError(passes!, '3')).toBeNull();
    expect(s.valueError(passes!, 'two')).toBe('Enter a whole number of 0 or more, for example 2.');
    expect(s.valueError(passes!, '2.5')).toBe('Enter a whole number of 0 or more, for example 2.');
    expect(s.valueError(passes!, '-1')).not.toBeNull();
    expect(s.valueError(depths, '1000, 4000')).toBeNull();
    expect(s.valueError(depths, '1000, x')).toBe(
      'Enter whole numbers of 0 or more separated by commas, for example 2000,8000,32000.',
    );
    expect(s.valueError(depths, '1000, 2.5')).not.toBeNull();
    expect(s.valueError(categories!, 'code,chat')).toBeNull();
  });
  it('sends only the values typed, as the bench reads them', () => {
    const d = s.toScenarioDraft('Mine', chosen);
    d.steps[1]!.values = { depths: ' 1000, 4000 ', kinds: '' };
    expect(s.readScenarioDraft(d, scenarios).spec?.steps[1]).toEqual({
      scenario: 'prefill',
      params: { depths: '1000,4000' },
    });
  });
  it('says what is wrong, step by step', () => {
    const d = s.toScenarioDraft('', { ...chosen, steps: [] });
    expect(s.readScenarioDraft(d, scenarios).errors).toEqual({
      name: 'Enter a name.',
      steps: 'Add at least one scenario.',
    });
    const bad = s.toScenarioDraft('Mine', {
      ...chosen,
      steps: [
        { scenario: 'decode', params: { passes: 'many' } },
        { scenario: 'nope', params: {} },
      ],
    });
    const r = s.readScenarioDraft(bad, scenarios);
    expect(r.spec).toBeNull();
    expect(r.steps[0]?.passes).toContain('Enter a whole number');
    expect(r.steps[1]?.['']).toContain('no scenario "nope"');
    const short = { ...s.toScenarioDraft('Mine', chosen), documents: true, output: '8' };
    expect(s.readScenarioDraft(short, scenarios).errors.output).toContain('At least 16 tokens');
  });
  it('starts from a suite on the bench prompts, or from the simple fields with their documents', () => {
    const d = { ...s.toScenarioDraft('Mine', chosen), documents: true };
    const suite = {
      id: 'quick',
      about: 'A first look.',
      minutes: 3,
      steps: [{ scenario: 'prefill', params: {} }],
    };
    const fromSuite = s.withSuite(d, suite);
    expect(fromSuite.documents).toBe(false);
    expect(fromSuite.name).toBe('Mine');
    expect(fromSuite.steps.map((x) => x.scenario)).toEqual(['prefill']);
    const fromSimple = s.scenarioDraftOf(s.toDraft('Mine', spec), [
      { scenario: 'decode', params: { passes: '3' } },
    ]);
    expect(s.readScenarioDraft(fromSimple, scenarios).spec).toEqual({
      corpus_id: 'code-docs',
      steps: [{ scenario: 'decode', params: { passes: '3' } }],
      prompt_tokens: 2048,
      output_tokens: 256,
    });
  });
  it('opens in the form it was saved in', () => {
    expect(s.toPresetDraft('A', spec, spec).form).toBe('simple');
    expect(s.toPresetDraft('A', spec, spec).scenarios.steps).toEqual([]);
    const opened = s.toPresetDraft('B', chosen, spec);
    expect(opened.form).toBe('scenarios');
    expect(s.presetSpec(opened, null, scenarios)).toEqual(chosen);
    expect(s.presetSpec({ ...opened, form: 'simple' }, null, scenarios)).toEqual(spec);
  });
  it("names its phases and itself; its limits are the console's to say", () => {
    expect(s.phases(chosen, scenarios)).toEqual([scenarios[0]!.title, scenarios[1]!.title]);
    expect(s.specText(chosen)).toBe("2 scenarios: decode, prefill · the bench's own prompts");
    expect(s.specText({ ...chosen, prompt_tokens: 2048, output_tokens: 256 })).toBe(
      '2 scenarios: decode, prefill · 2K documents, 256-token replies',
    );
    const many = ['a', 'b', 'c', 'd', 'e', 'f'].map((scenario) => ({ scenario, params: {} }));
    expect(s.stepsText(many)).toBe('a, b, c, d and 2 more');
    expect(s.cannotRun(chosen, 1024)).toBeNull();
  });
});
