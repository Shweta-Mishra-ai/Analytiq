/** The sidebar took 240 of a phone's 390 pixels, on every page. */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { render } from '../test/render'
import Layout from './Layout'
import * as client from '../api/client'

beforeEach(() => {
  vi.restoreAllMocks()
  vi.spyOn(client, 'apiGet').mockImplementation(async (path: string) =>
    (path === '/api/account' ? { is_admin: false } : { datasets: [] }) as never,
  )
})

const menu = () => document.getElementById('site-menu')!

describe('the menu on a phone', () => {
  it('stays out of the way until it is asked for', async () => {
    render(<Layout />)
    expect(menu().className).toMatch(/^hidden /)
    await userEvent.click(screen.getByRole('button', { name: 'Open menu' }))
    expect(menu().className).toMatch(/^fixed /)
    await userEvent.keyboard('{Escape}')
    expect(menu().className).toMatch(/^hidden /)
  })

  it('closes when a page is chosen, the open one included', async () => {
    render(<Layout />)
    for (const page of ['Dashboard', 'Dashboard']) {
      await userEvent.click(screen.getByRole('button', { name: 'Open menu' }))
      await userEvent.click(screen.getByRole('link', { name: page }))
      await waitFor(() => expect(menu().className).toMatch(/^hidden /))
    }
  })
})
