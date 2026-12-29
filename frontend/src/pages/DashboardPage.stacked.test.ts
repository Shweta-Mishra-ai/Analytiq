import { expect, it } from 'vitest'
import { stacked } from './DashboardPage'

it('stacks charts in reading order and leaves the arrangement alone', () => {
  const wide = [
    { i: 'c', x: 0, y: 5, w: 6, h: 9 },
    { i: 'b', x: 6, y: 0, w: 6, h: 5 },
    { i: 'a', x: 0, y: 0, w: 6, h: 5 },
  ]
  const before = JSON.stringify(wide)
  const phone = stacked(wide)
  expect(phone.map((t) => t.i)).toEqual(['a', 'b', 'c'])
  expect(phone.every((t) => t.x === 0 && t.w === 12)).toBe(true)
  expect(phone.map((t) => t.y)).toEqual([0, 5, 10])
  expect(JSON.stringify(wide)).toBe(before)
})
