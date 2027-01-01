# Running Analytiq for clients

What to set, what to watch and what to do when something goes wrong. The
figures are measurements of this app, not estimates.

## Before the first client

1. **Memory: at least 2 GB.** The app idles at about 270 MB, reaches 400 MB
   with three reports running and 770 MB while a CSV of a million rows
   (55 MB) loads. Excel files need more: see `MAX_FILE_MB` below.
2. **Set `APP_ADMIN_KEY`** to a long random value
   (`python3 -c "import secrets; print(secrets.token_urlsafe(32))"`).
   The Docker image sets `REQUIRE_AUTH=1`, so a deployment without it is
   locked: every request is refused and `/api/health` reports
   `"setup_required": true`. Running from a checkout without Docker, there is
   no such lock: without the key and with no accounts, the app is open to
   anyone who has the address. Set `REQUIRE_AUTH=1` on any such server that
   others can reach.
3. **Serve it over HTTPS.** Passwords and tokens travel in every request.
   Render and Railway do this for you.
4. **Persistent disk** mounted at `DATA_DIR`. Accounts, the token signing key
   and all client data live there.
5. **Set `SUPPORT_EMAIL`** so error screens tell clients whom to contact.
6. **Set `APP_PUBLIC_URL`** to the address clients use
   (`https://analytics.example.com`). Links in emails, report links, the
   Claude connector address and the return from a payment use it. Render and
   Railway tell the app the address they gave it, so there it is needed only
   for a domain of your own. Anywhere else, confirmation and password reset
   emails are not sent until it is set.
7. **Open `/admin` and read the top of the page.** It lists what is wrong
   with the settings: half a pair of keys, payments still in test mode, a
   mistyped GSTIN, email without an address. Below, **your address** should be
   your own; if it is not, every visitor looks the same to the sign-up and
   sign-in limits: set `CLIENT_IP_HEADER` to the header your proxy puts the
   visitor's address in.
8. **Agree terms with each client in writing.** The licence forbids any use
   without written authorization, and you hold their business data.

## Sizing

| Setting | Default | Meaning |
|---|---|---|
| `MAX_FILE_MB` | 50 | Largest upload. On top of 400 MB for the app, allow 20 MB of memory for each MB of an Excel file and 10 MB for each MB of a CSV: 50 MB files fit in 2 GB, 150 MB files need about 4 GB. |
| `MAX_HEAVY_JOBS` | 2 | Uploads, reports and trainings that run at once. Others wait up to `HEAVY_JOB_WAIT` (90 s), then are told the server is busy. With more memory and CPUs, raise it. |
| `MAX_MEDIA_MB` | 100 | Largest picture, video or document. |
| `MAX_MEDIA_JOBS` | 3 | Pictures, videos and documents worked on at once. |
| `DATASET_MEM_MB`, `RAG_MEM_MB` | 768, 256 | Memory for the datasets and knowledge bases used last. Lower them on a small instance: they are then read from storage more often. |
| `MAX_STORAGE_MB` | 1024 | Storage per client. A dataset takes about twice its file size. |
| `MAX_DATASETS` | 50 | Datasets per client. |
| `MIN_FREE_DISK_MB` | 300 | Uploads pause below this much free disk. |
| `RATE_LIMIT_PER_MINUTE` | 300 | API requests per caller per minute. |
| `DATA_TTL_DAYS` | 30 | Days after upload when a dataset is deleted. Clients see the date on the upload page. 0 keeps data until deleted by hand. |

Disk needed ≈ number of clients × `MAX_STORAGE_MB`, plus 1 GB. With more than
one server, the limits above are for each server, except storage, datasets
and the request rate, which are counted for all of them together.

## Clients

Open `/admin` on your deployment and enter the admin key. From there:

- create a client (give them the username and password over a channel you
  trust; they can change the password under **Account**);
- reset a lost password (signs out their sessions);
- delete a client and all of their data;
- see each client's storage, the server's memory, disk and running jobs;
- see recent errors and the saved backups;
- see each client's credits, give credits by hand (a payment you took outside
  the app) or take them back with a minus sign (**Credits ±**), and **make an
  account unlimited** (never charged);
- see what was sold, record refunds and get the invoices for your accountant
  ("Sales and refunds" below).

Clients look after themselves on their **Account** page: they change their
password and email address (with email on, the new address counts once the
link sent to it is opened, and the old one is told), and can delete their
account with all their data at once. Invoices and payment records stay.

Wrong passwords: after ten for one account from one internet address within 15
minutes, that address has to wait; the account's owner, elsewhere, can still
sign in. After a hundred from anywhere, everybody has to wait.

Anyone can also create their own account at the sign-in screen
(`SIGNUP_ENABLED`, on by default; at most 5 new accounts an hour from one
address). Set `SIGNUP_ENABLED=0` to create every account yourself.

Keeping free credits for real people:

- **Email confirmation** (with email set up, below): free credits start only
  once the address is confirmed; one mailbox, one account; throwaway inboxes
  refused.
- **Robot check**: set `TURNSTILE_SITE_KEY` and `TURNSTILE_SECRET` (free, from
  Cloudflare: dash.cloudflare.com → Turnstile → add a widget for your domain)
  and the sign-up form asks for it. Scripts cannot open accounts.
- **One pool per network**: accounts that signed up from the same network
  share `FREE_CREDITS_PER_NETWORK` (30) free credits a day, so opening more
  accounts from one place gains nothing. An office whose staff all sign up
  from one connection shares the pool too; raise it, or give those accounts
  credits on `/admin`. Accounts you create, and bought credits, are never in
  a pool.

## Credits and payments

Every account gets `FREE_DAILY_CREDITS` (5) free credits a day, renewed at
midnight in `CREDITS_TIMEZONE` (Asia/Kolkata); unused ones do not carry over.
Looking at data, dashboards, charts and insights is free. These cost credits
(`CREDIT_COSTS` changes them, as JSON):

| Action | Key | Credits |
|---|---|---|
| PDF report | `pdf_report` | 2 |
| Data health PDF | `health_report` | 2 |
| Model training | `ml_train` | 1 |
| AI chat answer | `chat` | 1 |
| AI answer from a client's documents | `kb_answer` | 1 |
| AI report from a client's documents | `kb_report` | 1 |
| Table read from a photo or video by AI | `ai_reading` | 1 |

The last three cost you money with every use. To give them away all the
same: `CREDIT_COSTS={"kb_answer": 0, "kb_report": 0, "ai_reading": 0}`.
Answers that only quote the documents, without a model, are free, and so are
the first ten chat questions a day the app finds no analysis for.

The Claude connector's report and training tools are charged the same way.
A charge is taken when the action starts and returned automatically if it
fails. Admins, the single-user mode, accounts you mark unlimited on `/admin`
and usernames listed in `FREE_USERS` (e.g. your own) are never charged.

Bought credits never expire. Packs (`CREDIT_PACKS`, JSON; prices in paise
and cents): Starter 50 credits ₹199 / $5, Pro 150 ₹499 / $12, Business 600
₹1,499 / $35.

### Switching on a payment provider

Each one is on as soon as its keys are set; set none, and the Billing page
says to contact support. **Use each provider's test mode first**, buy a pack
end to end, then swap in the live keys: a card for testing buys real credits,
so `/admin` keeps saying so while a provider is in test mode.

| Provider | Settings | Webhook to add in its dashboard |
|---|---|---|
| Razorpay: UPI, cards, netbanking, wallets (INR) | `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`, `RAZORPAY_WEBHOOK_SECRET` | `APP_PUBLIC_URL/api/billing/webhook/razorpay`, events `order.paid` and `payment.captured` |
| Stripe Checkout | `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET`, `STRIPE_CURRENCY` (`usd` or `inr`) | `APP_PUBLIC_URL/api/billing/webhook/stripe`, events `checkout.session.completed` and `checkout.session.async_payment_succeeded` |
| PayPal (USD) | `PAYPAL_CLIENT_ID`, `PAYPAL_CLIENT_SECRET`, `PAYPAL_MODE` (`sandbox` or `live`) | none: the server captures each payment itself |

Webhooks are a second path: credits are added when the buyer returns to the
app. When the buyer pays but closes the tab, the next visit to Billing asks
the provider, and so does the server by itself: every hour at first, once a
day after a week, for ten days. Set `APP_PUBLIC_URL`: Stripe and PayPal send
buyers back to it.

**Payments that take days.** A bank debit through Stripe, or a PayPal payment
under review, is shown to the buyer as on its way, asked about every hour for
30 days, and credited when it arrives. If you take bank debits, add Stripe's
event `checkout.session.async_payment_failed` to the webhook, so the buyer
sees at once when one fails. PayPal holds some payments until **you** accept
them (a currency your account does not hold, for example): you are told by
email to `SUPPORT_EMAIL` and at `ALERT_WEBHOOK_URL`, with PayPal's reason.

**Payments you must settle** are told to you the same way, once each, and
nothing is credited: less money or another currency than the order's, and a
payment for an account that has been deleted. Look the reference up in the
provider's dashboard and refund it, or give the credits on `/admin`. More
money than the order's is accepted: with Razorpay's "customer pays the fee"
the payment is the price plus the fee, and the invoice shows the price. (Buy
a pack in Razorpay's test mode first if you use that setting.)

UPI is taken through Razorpay, which confirms each payment. You can also
take UPI transfers straight to your own UPI ID, with no gateway fee: set
`UPI_ID` (and `UPI_PAYEE_NAME`). The Billing page then shows a QR code for the
exact amount of the pack and, on a phone, a button that opens the buyer's UPI
app with the amount filled in. Pay yourself ₹199 this way once, from a second
phone, before the first client does.
After paying, the buyer enters the 12-digit UPI reference (UTR). It waits
under **UPI payments to check** on `/admin`: find the reference and amount
in your bank or UPI app, then **Approve** (credits and an invoice are issued)
or **Reject** with a reason the buyer sees. A reference can be used once.

Faster: download your bank or UPI app's statement (CSV or Excel) and use
**Match bank statement** on `/admin`. Every waiting payment whose 12-digit
reference appears in the statement with the same amount is approved at once;
a reference found with a different amount is left for you, as it may be
another payment. You are told of each reported payment by email to
`SUPPORT_EMAIL` and at `ALERT_WEBHOOK_URL`, when those are set.

### Invoices

Every purchase gets a PDF numbered without gaps within the financial year
(`INVOICE_PREFIX`-2627-00001, ...; a tax invoice's number may have 16
characters, so at most 5 of them are the prefix), on the buyer's Billing page and emailed
to them when email is set up. With `GSTIN` set, rupee purchases get a **tax
invoice** showing the GST included in the price at `GST_RATE` (18) and the
`INVOICE_SAC` code; other purchases get a receipt.

- **The buyer's State** is asked for on the Billing page before the first
  purchase in rupees: a tax invoice for an online service has to name it,
  whatever the amount. A buyer in your own State (the first two digits of your
  GSTIN) is charged CGST and SGST, or UTGST in a union territory without a
  legislature; a buyer in another State or outside India, IGST. The price
  stays the same.
- **A business buyer** adds its name, address and GSTIN, and finds them on its
  invoice.
- An invoice keeps the details of its day. When you move or a client corrects
  an address, only later invoices change.

**Have your CA look at one invoice before you sell**, and ask three things the
app does not decide: the SAC and rate of your service, how to treat sales to
buyers abroad (it charges IGST in rupees and nothing in dollars; exports can
be zero-rated under a letter of undertaking), and the credit note a refund
needs. The app makes no credit notes, no e-invoices (IRN) and no returns.

### Sales and refunds

**Sales** on `/admin` lists the purchases of a period with their totals and
the GST in them. A sale belongs to the Indian day of its invoice. **Download
invoices (CSV)** is the list your accountant needs: one row for each invoice
with its taxable value, CGST, SGST, IGST and whether it was refunded.

To refund a purchase:

1. Send the money back in the payment provider's dashboard, or by UPI. The app
   cannot move money.
2. Press **Refunded…** beside the sale. It is marked, and what is left of the
   pack's credits is taken back. Credits already used are not, and a balance
   never falls below zero.

Payments that only you can settle (see "Payments you must settle" above) are
listed there too, until you press **Settled**.

### Email

Set `SMTP_HOST`, `SMTP_PORT` (587, or 465 for SSL), `SMTP_USER`,
`SMTP_PASSWORD` and `SMTP_FROM` for any mail service (a Gmail or Zoho
address with an app password, Brevo, Amazon SES). With email on:

- a new sign-up must confirm its address before its free daily credits start
  (`REQUIRE_EMAIL_VERIFICATION`, on); bought credits work at once;
- **Forgot password?** on the sign-in screen emails a one-hour, single-use
  link;
- buyers are emailed their receipt.

One mailbox, one account: addresses are compared the way they deliver (case,
and Gmail's dots and +tags, ignored), and common throwaway-inbox domains are
refused. Accounts you create on `/admin`, and accounts made before email was
switched on, keep their free credits without confirming.

### Before providers will switch your account on

They check your site for these public pages, which the app serves:
`/pricing`, `/terms`, `/privacy`, `/refunds`, `/contact`. Set
`BUSINESS_NAME`, `BUSINESS_ADDRESS`, `BUSINESS_PHONE` and `SUPPORT_EMAIL`;
until you do, those pages show "not set" where they belong. The policy text
is a starting draft: have it reviewed for your business (refund window,
governing law, GST on invoices).

## Clients who use Claude

No AI key is needed on the server for this. A client with their own Claude
account (any plan; the free plan allows one custom connector) connects it to
Analytiq and asks questions in plain words; Analytiq does the calculations
and Claude writes the answer.

Each client does this once, from **Account → Use Analytiq in Claude**:

1. **Create key.** It is shown once.
2. In Claude: **Customize → Connectors → Add → Add custom connector**.
3. Paste the connector address, choose **No sign in**, and add the request
   header `Authorization` with the value `Bearer <key>`.

The key does not expire, opens the analysis tools only (not the web app or
the password), and stops working when the client replaces or removes it or
you delete the account. Details and the list of tools: [MCP.md](MCP.md).

The AI features *inside the web app* are separate: they need
`ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY` or a local model
(`LOCAL_LLM_URL`). Without one:

- every analysis, chart, forecast, model and PDF report works as usual (none
  of them uses an AI model to calculate);
- the AI Chat page says chat is not switched on and points clients to the
  Claude connector instead;
- knowledge-base answers and reports quote the matching passages of the
  client's documents, word for word with their sources, instead of writing a
  summary.

## Backups

**Scheduled.** A snapshot of everything (accounts, the signing key, every
client's data) is written every `BACKUP_EVERY_HOURS` (24) to
`DATA_DIR/backups`, and the newest `BACKUP_KEEP` (3) are kept. A snapshot is
skipped, with a warning in the log, when it would leave less than
`MIN_FREE_DISK_MB` free. `/admin` lists them, takes one on demand and
downloads any of them.

These cover a deleted dataset, a bad release or a damaged file. **They do not
cover losing the disk**, because they are on it. For that, copy one off the
server on a schedule, from any machine with `curl`:

```
curl -fsS -H "Authorization: Bearer $APP_ADMIN_KEY" \
  https://YOUR-APP/api/admin/backup -o analytiq-$(date +%F).tar.gz
```

Treat every backup as secret: it holds all client data.

**Restore** on one server: stop the app, unpack the archive so that its
`data/` folder becomes `DATA_DIR`, start the app. With several servers: see
below. Try a restore once before you need one. Restore only backups your own
server made: they hold stored Python objects, and one that somebody prepared
can run programs on your server.

## When a client reports a problem

- An error screen quotes a **reference** (for example `3f9a1c2b7d10`).
  `/admin` lists recent errors by reference with the request, the client and
  the error; the server log has the full traceback under `ref=3f9a1c2b7d10`.
- To be told as errors happen, set `ALERT_WEBHOOK_URL` to an incoming webhook
  (Slack, Discord with `/slack` appended, or similar). At most one message
  every five minutes, with a count of the rest.
- "The server is busy": more heavy jobs were waiting than `MAX_HEAVY_JOBS`
  allows. Occasional is normal; frequent means more memory and a higher limit.
- "Too many requests": the caller passed `RATE_LIMIT_PER_MINUTE`.
- "Storage limit" or "the most this account can hold": the client's quota.
  They delete datasets, or you raise the limit.
- "Out of storage space": the disk is nearly full. Enlarge it or lower
  `DATA_TTL_DAYS`.

Requests that fail with a server error or take over 30 seconds are logged
with their reference, path, duration and client.

## Not included

- Reminders before a client's data expires: the date is on the upload page.
- Filing GST returns, credit notes and e-invoices: the invoices are numbered,
  kept, and downloaded as a list on `/admin`; the rest is yours (or your CA's).
- Sending refunds: that is done where the money was received.
- Alerts when the server is *down* (as opposed to failing a request): point an
  uptime monitor at `/api/health`.
- Copying backups off the server: schedule the `curl` above somewhere else.
- Without SMTP settings, no email is sent: sign-ups get free credits
  without confirming, and an admin resets lost passwords on `/admin`.

## Growing

One server is the right size until the measurements below say otherwise.
Measured on this app: 12 clients each generating reports at the same time,
with a 520,000-row file in the mix, peaked at 1.3 GB of memory with no
errors; the slowest report then took 59 s because `MAX_HEAVY_JOBS` (2) let
two run at once and the rest queued.

In order, as clients grow:

1. **Watch `/admin`**: memory, heavy jobs waiting, disk free.
2. **Bigger instance, more parallel jobs**: with 4 GB and 2 CPUs set
   `MAX_HEAVY_JOBS=4`; with 8 GB and 4 CPUs, 8. This is a settings change.
3. **More than one server**, when one large instance is regularly busy, or
   when a restart must not interrupt anybody. Not before: it adds a database
   and a bucket to pay for and to look after, and a single user is not served
   any faster.

## More than one server

Any number of servers can work side by side, behind any load balancer; a
client may be sent to another one with every request. They share two things:

- **a PostgreSQL database** (`DATABASE_URL`) with accounts, credits, payments,
  invoices, limits and the list of clients' data;
- **a private bucket** in S3-compatible storage (`S3_BUCKET` and the settings
  after it) with clients' files. Without a bucket, `DATA_DIR` must be one
  folder that every server mounts and that outlives a restart.

Tested with PostgreSQL 16 and a stand-in for S3, with two running servers, one
of them killed at work, and with the database and the bucket cut off. No real
bucket was used: upload a file and make a report with yours before you move
clients to it.

Several workers on one machine need neither: `DATABASE_URL=sqlite:////srv/data/app.db`,
with `DATA_DIR` on the same disk, and `--workers 4` for uvicorn. (Tried with
three.)

### Setting it up

1. Create the database and the bucket, both closed to the public.
2. Give every server **the same settings**: the two above, the admin key, the
   payment, email and AI keys, and `APP_PUBLIC_URL`. The key that signs
   sign-ins is made once and kept in the database.
3. Each server opens up to three times `DB_POOL_SIZE` (5) connections to the
   database. All of them together must stay below what your database allows.
4. Start them and open `/admin`: **To put right on the server** says when the
   database cannot be reached, when the bucket cannot be written to, and when
   a server uses other storage than the rest.

On Render, a service with a disk cannot have more than one instance. In
`render.yaml`, take out `disk:` and `DATA_DIR`, and add:

```yaml
    numInstances: 2
    envVars:                      # besides the others
      - key: DATABASE_URL
        fromDatabase: {name: analytiq-db, property: connectionString}
      - key: S3_BUCKET
        sync: false
      - key: S3_ENDPOINT_URL      # not for AWS
        sync: false
      - key: S3_REGION
        sync: false
      - key: S3_ACCESS_KEY_ID
        sync: false
      - key: S3_SECRET_ACCESS_KEY
        sync: false

databases:
  - name: analytiq-db
```

(Written from Render's documentation, not tried there.)

### Moving an existing server

Accounts, passwords, credits, payments, invoices, datasets and knowledge bases
come along, and invoice numbers go on where they were. Clients stay signed
in, unless the new servers were started before the move and have made a
sign-in key of their own; the command says so.

1. **Stop the old server.** What it changes during the move would be missed.
2. With the new servers' settings and the old `DATA_DIR`, see what would be
   copied, then copy it:

   ```
   python -m app.migrate --dry-run
   python -m app.migrate
   ```

   Where the old disk cannot be reached from a command line, download
   everything from `/admin` as the last thing before stopping the server, and
   put that in from any machine that reaches the database and the bucket:
   `python -m app.migrate --restore analytiq-backup-….tar.gz`.
3. Read the last lines: anything that could not be copied is named. The
   command can be repeated until nothing is; nothing is copied twice.
4. Start the new servers. The old folder was only read, so the way back is to
   start the old server again, without what clients did since.

**Do not run it again once clients use the new servers.** It refuses, and
`--again` would bring back what they have deleted since.

### Backups and restoring

One of the servers takes the scheduled backup for all of them. With a bucket
it is kept there and holds **the database only**: switch on versioning or
replication in the bucket itself, which holds the clients' files. **Download
everything now** on `/admin` has both.

To restore, stop every server, create a **new, empty database**, and with
`DATABASE_URL` set to it:

```
python -m app.migrate --restore analytiq-backup-….tar.gz
```

The files are taken from the archive, or found in the bucket when the archive
holds the database only. What clients uploaded after the backup was made is
in no list any more, and is deleted from the bucket after a day.

If the bucket or the shared folder was lost, replaced or put back by itself,
the servers refuse to use it and `/admin` says so. Then:

```
python -m app.migrate --check-storage
```

goes on with what is there, and names the datasets whose files are gone.

### When a part is away

| Away | What clients see | What you see |
|---|---|---|
| One server | nothing, once the load balancer has noticed; what it was working on fails; the credits for it are given back within about 70 minutes | |
| The database | "Try again in a moment" (503) on everything | `/api/health` answers 200 with `"database": "unreachable"`, so servers are not restarted for it; `/admin` opens with the admin key and says what is away |
| The bucket | sign-in, billing and charts of data still in memory work; opening other files does not (503) | `/admin` says so |

Each comes back by itself when the database or the bucket does. Errors that
could not be stored meanwhile are stored then.
