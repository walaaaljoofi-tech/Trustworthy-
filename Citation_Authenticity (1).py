"""Citation authenticity verification using Crossref.

The checker accepts structured bibliographic metadata and compares it with
registered publication records. The default similarity thresholds are
heuristic and should be assessed on labeled development data.

A missing record is inconclusive, and metadata agreement does not establish
whether a publication supports a scientific claim.

Requires Python 3.9 or later and the requests package.
"""
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from urllib.parse import quote, unquote

import requests


# Bibliographic text normalization
def normalize(text):
    text = unicodedata.normalize('NFKD', str(text)).casefold()
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in text
                            if not unicodedata.combining(c)).split())


def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def clean_doi(value):
    value = unquote(str(value).strip())
    return re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)', '', value,
                  flags=re.I).lower()


class CitationChecker:
    def __init__(self, email=None, title_threshold=0.93, interval=1.0):
        self.email = email
        self.title_threshold = title_threshold
        self.interval = interval
        self.session = requests.Session()
        self.session.headers['User-Agent'] = 'CitationAuthenticityChecker/1.0' + (
            f' (mailto:{email})' if email else '')
        self.cache = {}
        self.last_request = 0

    # Crossref requests, caching and rate-limit handling
    def _get(self, path, params=None):
        params = dict(params or {})
        if self.email:
            params['mailto'] = self.email
        key = (path, tuple(sorted(params.items())))
        if key in self.cache:
            return self.cache[key]
        for attempt in range(4):
            time.sleep(max(0, self.interval - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                response = self.session.get('https://api.crossref.org' + path,
                                            params=params, timeout=(10, 30))
                if response.status_code == 404:
                    return None
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == 3:
                        raise RuntimeError(f'Crossref HTTP {response.status_code}')
                    retry = response.headers.get('Retry-After', '')
                    # Respect the server's requested retry interval.
                    delay = float(retry) if retry.isdigit() else 2 ** (attempt + 1)
                    if delay > 60:
                        raise RuntimeError('Rate limited; retry this citation later')
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                message = response.json()['message']
                self.cache[key] = message
                return message
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    # Compare the supplied fields with the registered publication metadata.
    def _compare(self, ref, work):
        titles = work.get('title', [])
        title = titles[0] if titles else ''
        years = set()
        for field in ('published', 'published-print', 'published-online', 'issued'):
            parts = work.get(field, {}).get('date-parts', [])
            if parts and parts[0]:
                years.add(str(parts[0][0]))
        families = [a['family'] for a in work.get('author', []) if a.get('family')]
        checks = {}
        score = None
        if ref.get('title') and title:
            score = similarity(ref['title'], title)
            checks['title'] = score >= self.title_threshold
        if ref.get('year') and years:
            checks['year'] = str(ref['year']) in years
        if ref.get('first_author') and families:
            checks['first_author'] = normalize(ref['first_author']) == normalize(families[0])
        containers = work.get('container-title', [])
        if ref.get('venue') and containers:
            checks['venue'] = max(similarity(ref['venue'], v) for v in containers) >= 0.90
        return {'doi': work.get('DOI'), 'title': title, 'years': sorted(years),
                'authors': families, 'venue': containers, 'checks': checks,
                'title_similarity': round(score, 4) if score is not None else None,
                'official_url': 'https://doi.org/' + work.get('DOI', '')}

    def check(self, title=None, doi=None, year=None, first_author=None, venue=None):
        """Evaluate a structured citation against Crossref records.

        Supply the first author's surname, such as Hendricks.

        matched: sufficient metadata agree.
        doi_exists: the DOI exists, but citation identity remains unconfirmed.
        metadata_mismatch: the supplied metadata conflict with the DOI record.
        review_required, not_found, unable_to_verify: unresolved outcomes.
        """
        ref = dict(title=title, doi=doi, year=year, first_author=first_author, venue=venue)
        result = {'input': ref, 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
                  'source': 'Crossref', 'status': None, 'reason': '', 'candidates': []}
        try:
            # Prefer direct DOI resolution when a DOI is supplied.
            if doi:
                identifier = clean_doi(doi)
                if not re.fullmatch(r'10\.\d{4,9}/\S+', identifier):
                    result.update(status='invalid_input', reason='Invalid DOI syntax')
                    return result
                work = self._get('/works/' + quote(identifier, safe=''))
                if work is None:
                    result.update(status='not_found', reason='DOI not found in Crossref; may belong to another agency')
                    return result
                item = self._compare(ref, work)
                result['candidates'] = [item]
                if False in item['checks'].values():
                    result.update(status='metadata_mismatch', reason='Supplied DOI conflicts with supplied metadata; inspect candidate')
                elif item['checks'].get('title') and (item['checks'].get('year') or item['checks'].get('first_author')):
                    result.update(status='matched', reason='DOI, title and supporting metadata agree')
                else:
                    result.update(status='doi_exists', reason='DOI exists; provide title and year or first author to verify identity')
            # Otherwise, search using the available bibliographic fields.
            elif title and len(normalize(title).split()) >= 3:
                query = ' '.join(str(v) for v in (title, first_author, year) if v)
                data = self._get('/works', {'query.bibliographic': query, 'rows': 5})
                items = [self._compare(ref, w) for w in (data or {}).get('items', [])]
                items.sort(key=lambda x: x['title_similarity'] or 0, reverse=True)
                result['candidates'] = items
                strong = [i for i in items if i['checks'].get('title')
                          and False not in i['checks'].values()
                          and (i['checks'].get('year') or i['checks'].get('first_author'))]
                if len(strong) == 1:
                    # Record the unique candidate that satisfies the metadata checks.
                    result['matched_doi'] = strong[0]['doi']
                    result.update(status='matched', reason='One strong bibliographic match among retrieved candidates')
                elif items:
                    result.update(status='review_required', reason='Ambiguous or insufficient metadata; review candidates')
                else:
                    result.update(status='not_found', reason='No Crossref candidates; this does not establish fabrication')
            else:
                result.update(status='invalid_input', reason='Provide DOI or a title of at least three words')
        except (requests.RequestException, RuntimeError, ValueError, KeyError, TypeError) as exc:
            result.update(status='unable_to_verify', reason=f'{type(exc).__name__}: {exc}')
        return result


# Example: verify a known publication using its title, author and year.
if __name__ == '__main__':
    checker = CitationChecker()  # Optional: email='your_actual_email@example.org'
    result = checker.check(
        title='Crossref: The sustainable source of community-owned scholarly metadata',
        first_author='Hendricks', year=2020)
    print(json.dumps(result, ensure_ascii=False, indent=2))
