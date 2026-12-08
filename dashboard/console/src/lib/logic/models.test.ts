import { describe, expect, it } from 'vitest';
import type { Model } from '../api/types.ts';
import { fitting, shownModels } from './models.ts';

const model = (id: string, servable = true): Model => ({
  id,
  arch: 'a',
  path: id,
  settings_file: `models/${id}.env`,
  weights_id: null,
  size_gb: 1,
  max_context_tokens: 4096,
  cards: 1,
  servable,
  reason: null,
});
const ids = (list: Model[]) => list.map((m) => m.id).join('');

describe('the models in plain sight', () => {
  it('are all of them while they fit, the ones that cannot be served last', () => {
    expect(ids(shownModels([model('x', false), model('a'), model('b')], 'a'))).toBe('abx');
  });
  it('are four at most, and always the chosen one', () => {
    const many = ['a', 'b', 'c', 'd', 'e', 'f'].map((id) => model(id));
    expect(ids(shownModels(many, 'b'))).toBe('abcd');
    expect(ids(shownModels(many, 'f'))).toBe('abcf');
    expect(ids(shownModels(many, null))).toBe('abcd');
    expect(ids(shownModels(many, 'gone'))).toBe('abcd');
  });
  it('are as many as fit in one row, the chosen one alone on a phone', () => {
    const many = 'abcdefghijklmnopqr'.split('').map((id) => model(id));
    expect(ids(shownModels(many, 'k', 1))).toBe('k');
    expect(ids(shownModels(many, null, 1))).toBe('a');
    expect(ids(shownModels(many, 'k', 6))).toBe('abcdek');
  });
  it('keep the one being served in sight while there is room, without moving the others', () => {
    const many = 'abcdefghijklmnopqr'.split('').map((id) => model(id));
    expect(ids(shownModels(many, 'k', 4, 'q'))).toBe('abkq');
    expect(ids(shownModels(many, 'k', 1, 'q'))).toBe('k');
    expect(ids(shownModels(many, 'b', 4, 'b'))).toBe('abcd');
  });
});

describe('how many model cards fit', () => {
  it('is one row of 280 px cards with 10 px gaps, from one to six', () => {
    expect(fitting(0)).toBe(4);
    expect(fitting(340)).toBe(1);
    expect(fitting(570)).toBe(2);
    expect(fitting(1149)).toBe(3);
    expect(fitting(1150)).toBe(4);
    expect(fitting(1750)).toBe(6);
    expect(fitting(4000)).toBe(6);
  });
});
