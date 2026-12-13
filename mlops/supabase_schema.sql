-- Run once in Supabase: SQL Editor -> New query -> paste -> Run.
-- The public website key may only ADD rows and upload photos. It can never read anything back.
-- You read the data from your own PC with the private service key (mlops/monitor.py, review_feedback.py).

create table if not exists public.predictions (
  id            bigint generated always as identity primary key,
  created_at    timestamptz not null default now(),
  model_version text   not null check (char_length(model_version) <= 64),
  predicted     text   not null check (predicted in ('dew','fogsmog','frost','glaze','hail','lightning','not_weather','rain','rainbow','rime','sandstorm','snow')),
  confidence    real   not null check (confidence between 0 and 1),
  latency_ms    real   check (latency_ms between 0 and 60000)
);

create table if not exists public.feedback (
  id            bigint generated always as identity primary key,
  created_at    timestamptz not null default now(),
  model_version text   not null check (char_length(model_version) <= 64),
  predicted     text   not null check (predicted in ('dew','fogsmog','frost','glaze','hail','lightning','not_weather','rain','rainbow','rime','sandstorm','snow')),
  confidence    real   not null check (confidence between 0 and 1),
  verdict       text   not null check (verdict in ('correct','wrong')),
  user_label    text   check (user_label in ('dew','fogsmog','frost','glaze','hail','lightning','not_weather','rain','rainbow','rime','sandstorm','snow')),
  photo_path    text   check (char_length(photo_path) <= 80),
  review_status text   not null default 'pending' check (review_status in ('pending','accepted','rejected')),
  final_label   text   check (final_label in ('dew','fogsmog','frost','glaze','hail','lightning','not_weather','rain','rainbow','rime','sandstorm','snow')), -- set by the human reviewer
  -- a "wrong" answer must say what it really is, and must differ from the guess
  constraint wrong_needs_label check (verdict = 'correct' or (user_label is not null and user_label <> predicted))
);

alter table public.predictions enable row level security;
alter table public.feedback    enable row level security;

drop policy if exists "website can add predictions" on public.predictions;
create policy "website can add predictions" on public.predictions for insert to anon with check (true);

-- anon may only insert a NEW, still-pending row (it cannot pre-approve its own feedback)
drop policy if exists "website can add feedback" on public.feedback;
create policy "website can add feedback" on public.feedback for insert to anon with check (review_status = 'pending' and final_label is null);

-- private bucket for shared photos: JPEG only, max 1 MB each
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('feedback-photos', 'feedback-photos', false, 1048576, array['image/jpeg'])
on conflict (id) do update set public = false, file_size_limit = 1048576, allowed_mime_types = array['image/jpeg'];

drop policy if exists "website can upload feedback photos" on storage.objects;
create policy "website can upload feedback photos" on storage.objects for insert to anon
  with check (bucket_id = 'feedback-photos');
