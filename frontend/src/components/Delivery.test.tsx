/**
 * The delivery panel hands out a link that opens a report with no
 * sign-in. Two things it must get right, and both are here: the request
 * it sends, and what it tells the person about what they are handing
 * over. A share control that does not say when the link stops working,
 * or that offers no way back, is how a report ends up circulating a year
 * after the data behind it moved on.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { render } from '../test/render'
import Delivery from './Delivery'
import * as client from '../api/client'

const DAY = 86400

const artifact = {
  artifact_id: 'a1',
  dataset_id: 'ds1',
  kind: 'health-report',
  format: 'pdf',
  filename: 'health.pdf',
  title: 'Health report',
  size_bytes: 240_000,
  created_at: Date.now() / 1000 - 60,
  expires_at: Date.now() / 1000 + 30 * DAY,
  shared: false,
  share_views: 0,
  shares_revoked: false,
}

const schedule = {
  schedule_id: 's1',
  dataset_id: 'ds1',
  kind: 'health-report',
  cadence: 'weekly',
  hour: 7,
  timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
  recipients: [] as string[],
  enabled: true,
  last_run_at: 0,
  last_status: '',
  last_artifact_id: '',
  paused: '',
  next_run_at: Date.now() / 1000 + 5 * DAY,
}

function mockGets(
  artifacts: unknown[],
  schedules: unknown[] = [],
  cannot_email = '',
) {
  return vi.spyOn(client, 'apiGet').mockImplementation((path: string) =>
    Promise.resolve(
      path.startsWith('/api/artifacts')
        ? { artifacts }
        : { schedules, cannot_email },
    ) as never,
  )
}

beforeEach(() => {
  vi.restoreAllMocks()
})

describe('reports that were already built', () => {
  it('says when each one will be removed, not just when it was made', async () => {
    mockGets([artifact])
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText(/removed in 30 days/)).toBeTruthy()
  })

  it('offers somewhere to start rather than an empty box', async () => {
    mockGets([])
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText(/Nothing built yet/)).toBeTruthy()
  })

  it('does not crash the page when the response is not what was expected', async () => {
    // A proxy error page, a half-finished deploy. The Reports page above
    // this panel is what the user actually came for.
    vi.spyOn(client, 'apiGet').mockResolvedValue({ oops: true } as never)
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText(/Nothing built yet/)).toBeTruthy()
  })
})

describe('finding one', () => {
  const others = Array.from({ length: 12 }, (_, i) => ({
    ...artifact,
    artifact_id: `b${i}`,
    dataset_id: 'other',
    dataset: 'march.csv',
    title: `Review ${i}`,
    client: i === 11 ? 'Globex' : 'Acme',
  }))

  it('shows this dataset’s, with the others one click away', async () => {
    mockGets([artifact, ...others])
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText('Health report')).toBeTruthy()
    expect(screen.queryByText(/Review 0/)).toBeNull()

    await userEvent.click(screen.getByRole('button', { name: 'Show all 13' }))
    expect(screen.getAllByText(/march\.csv/)).toHaveLength(9)
    // Ten at first, and the rest when they are wanted.
    expect(screen.queryByText(/Review 11/)).toBeNull()
    await userEvent.click(screen.getByRole('button', { name: /Show more \(3 left/ }))
    expect(screen.getByText(/Review 11/)).toBeTruthy()

    await userEvent.click(
      screen.getByRole('button', { name: 'Only this dataset' }),
    )
    expect(screen.queryByText(/Review 0/)).toBeNull()
  })

  it('by its client, among many', async () => {
    mockGets(others)
    render(<Delivery />)
    await userEvent.type(await screen.findByLabelText('Find a report'), 'glob')
    expect(screen.getByText(/Review 11/)).toBeTruthy()
    expect(screen.getAllByRole('button', { name: /Download/ })).toHaveLength(1)
    await userEvent.type(screen.getByLabelText('Find a report'), 'xyz')
    expect(screen.getByText('No report here matches “globxyz”.')).toBeTruthy()
  })

  it('says who it was for and what it had to go without', async () => {
    mockGets([{ ...artifact, client: 'Acme', skipped: ['forecast'] }])
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText('for Acme')).toBeTruthy()
    expect(screen.getByText('Built without its outlook.')).toBeTruthy()
  })

  it('saves it under its own name', async () => {
    mockGets([{ ...artifact, filename: 'Acme - Health.pdf' }])
    const blob = new Blob(['x'])
    vi.spyOn(client, 'apiFile').mockResolvedValue({
      blob,
      filename: '',
      skipped: [],
    })
    const save = vi.spyOn(client, 'saveFile').mockImplementation(() => {})
    render(<Delivery datasetId="ds1" />)
    await userEvent.click(await screen.findByRole('button', { name: /Download/ }))
    await waitFor(() =>
      expect(save).toHaveBeenCalledWith({
        blob,
        filename: 'Acme - Health.pdf',
      }),
    )
  })
})

describe('the share link', () => {
  it('asks for one, and says what it grants and when it lapses', async () => {
    mockGets([artifact])
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue({
      url: 'http://x/api/shared/tok',
      expires_at: Date.now() / 1000 + 7 * DAY,
    } as never)

    const user = userEvent.setup()
    render(<Delivery datasetId="ds1" />)
    await user.click(await screen.findByRole('button', { name: /Get a link/ }))

    await waitFor(() => expect(post).toHaveBeenCalled())
    expect(post.mock.calls[0][0]).toBe('/api/artifacts/a1/share')

    expect(screen.getByText('http://x/api/shared/tok')).toBeTruthy()
    // The three things the person handing it over has to know.
    const note = screen.getByText(/no sign-in/)
    expect(note.textContent).toMatch(/stops working in 7 days/)
    expect(note.textContent).toMatch(/grants nothing else/)
    expect(note.textContent).toMatch(/withdraw it/)
  })

  it('offers withdrawing it on a report that is already shared', async () => {
    mockGets([{ ...artifact, shared: true, share_views: 3 }])
    const del = vi.spyOn(client, 'apiDelete').mockResolvedValue({} as never)

    const user = userEvent.setup()
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText(/shared · 3 views/)).toBeTruthy()

    await user.click(screen.getByRole('button', { name: /Withdraw/ }))
    await waitFor(() =>
      expect(del).toHaveBeenCalledWith('/api/artifacts/a1/share'),
    )
  })

  it('does not offer to withdraw a link that was never made', async () => {
    mockGets([artifact])
    render(<Delivery datasetId="ds1" />)
    await screen.findByRole('button', { name: /Get a link/ })
    expect(screen.queryByRole('button', { name: /Withdraw/ })).toBeNull()
  })
})

describe('schedules', () => {
  it('sends the cadence, hour and recipients the user chose', async () => {
    mockGets([])
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue({} as never)

    const user = userEvent.setup()
    render(<Delivery datasetId="ds1" />)

    await user.selectOptions(await screen.findByLabelText('How often'), 'monthly')
    await user.selectOptions(screen.getByLabelText('At'), '9')
    await user.type(screen.getByLabelText(/Email it to/), 'cfo@client.com')
    await user.click(screen.getByRole('button', { name: /Add schedule/ }))

    await waitFor(() => expect(post).toHaveBeenCalled())
    expect(post.mock.calls[0][1]).toMatchObject({
      dataset_id: 'ds1',
      cadence: 'monthly',
      hour: 9,
      recipients: ['cfo@client.com'],
      // Nine o'clock here. The server's own clock is somewhere else.
      timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
    })
  })

  it('asks for what the page asks for, and says so', async () => {
    /* Whatever was typed on the page went on the reports downloaded from
       it. The one that arrived on Monday was "Data Analysis Report", for
       nobody, by nobody. */
    mockGets([])
    const post = vi.spyOn(client, 'apiPost').mockResolvedValue({} as never)
    const settings = {
      title: 'FY24 Review',
      client_name: 'Acme',
      agency_name: 'Mishra & Co',
      include_ml: true,
    }
    render(<Delivery datasetId="ds1" settings={settings} />)
    expect(
      await screen.findByText(/reports will be for Acme by Mishra & Co, as/),
    ).toBeTruthy()
    await userEvent.selectOptions(screen.getByLabelText('Report'), 'report')
    expect(
      screen.getByText(/be “FY24 Review” for Acme by Mishra & Co, as filled/),
    ).toBeTruthy()
    await userEvent.click(screen.getByRole('button', { name: /Add schedule/ }))
    await waitFor(() => expect(post).toHaveBeenCalled())
    expect(post.mock.calls[0][1]).toMatchObject({ params: settings })
  })

  it('says when its reports will carry no name', async () => {
    mockGets([], [{ ...schedule, client: 'Acme', agency_name: 'M & Co' }])
    render(
      <Delivery
        datasetId="ds1"
        settings={{ title: 'T', client_name: ' ', agency_name: '' }}
      />,
    )
    expect(
      await screen.findByText(/No names are filled in above/),
    ).toBeTruthy()
    // One that is already set up keeps those it was given.
    expect(await screen.findByText('for Acme by M & Co')).toBeTruthy()
  })

  it('names the day, and whose clock the hour is on', async () => {
    mockGets([], [
      schedule,
      { ...schedule, schedule_id: 's2', timezone: 'Asia/Tokyo' },
      { ...schedule, schedule_id: 's3', cadence: 'monthly', timezone: '' },
    ])
    render(<Delivery datasetId="ds1" />)
    expect(
      await screen.findByText('Health report, every Monday at 07:00'),
    ).toBeTruthy()
    expect(screen.getByText(/every Monday at 07:00 \(Asia\/Tokyo\)/)).toBeTruthy()
    expect(
      screen.getByText(/on the 1st of the month at 07:00 \(server time\)/),
    ).toBeTruthy()
    expect(screen.getAllByText('next in 5 days')).toHaveLength(3)
  })

  it('says a late one is on its way, not when it should have been', async () => {
    mockGets([], [{ ...schedule, next_run_at: Date.now() / 1000 - 5 }])
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText('next in a few minutes')).toBeTruthy()
  })

  it('says why one is paused, and does not promise a next run', async () => {
    mockGets([], [
      {
        ...schedule,
        paused: 'The Free plan does not include scheduled reports.',
        next_run_at: 0,
      },
    ])
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText('paused')).toBeTruthy()
    expect(screen.getByText(/does not include scheduled/)).toBeTruthy()
    expect(screen.getByRole('link', { name: 'See plans' })).toBeTruthy()
    expect(screen.queryByText(/next/)).toBeNull()
  })

  it('says before an address is typed that it cannot be emailed', async () => {
    mockGets([], [], 'no email configured on this server')
    render(<Delivery datasetId="ds1" />)
    expect(
      await screen.findByText(/cannot be emailed yet: no email configured/),
    ).toBeTruthy()
  })

  it('answers beside the button that was pressed', async () => {
    // At the top of the panel it was off the screen, and pressing the
    // button looked like it did nothing.
    mockGets([])
    vi.spyOn(client, 'apiPost').mockRejectedValue(
      new Error('The Free plan does not include scheduled reports.'),
    )
    render(<Delivery datasetId="ds1" />)
    await userEvent.click(
      await screen.findByRole('button', { name: /Add schedule/ }),
    )
    const said = await screen.findByText(/does not include scheduled/)
    const heading = screen.getByText('Send it on a schedule')
    expect(
      heading.compareDocumentPosition(said) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it('shows a schedule with no recipients as waiting here, not as sending', async () => {
    mockGets([], [
      {
        schedule_id: 's1',
        dataset_id: 'ds1',
        kind: 'health-report',
        cadence: 'weekly',
        hour: 7,
        recipients: [],
        enabled: true,
        last_run_at: 0,
        last_status: '',
        last_artifact_id: '',
        next_run_at: Date.now() / 1000 + 2 * DAY,
      },
    ])
    render(<Delivery datasetId="ds1" />)
    expect(await screen.findByText('waits here')).toBeTruthy()
  })

  it('leaves another dataset’s schedules off this dataset’s page', async () => {
    mockGets([], [
      {
        schedule_id: 's2',
        dataset_id: 'other',
        kind: 'report',
        cadence: 'daily',
        hour: 7,
        recipients: [],
        enabled: true,
        last_run_at: 0,
        last_status: '',
        last_artifact_id: '',
        next_run_at: Date.now() / 1000 + DAY,
      },
    ])
    render(<Delivery datasetId="ds1" />)
    await screen.findByRole('button', { name: /Add schedule/ })
    expect(screen.queryByText('waits here')).toBeNull()
  })
})
