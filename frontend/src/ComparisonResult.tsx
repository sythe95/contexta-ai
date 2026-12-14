import { Eye } from 'lucide-react'

export interface RevisionChoice {
  revision_id: string
  source: string
}

export interface PassageClaim {
  passage_id: string
  page: number
  quote: string
}

export interface ComparisonSide extends RevisionChoice {
  claims: PassageClaim[]
  missing_facts?: string[]
}

export interface RevisionComparison {
  status: 'complete' | 'partial' | 'insufficient_evidence' | 'clarification_required'
  sides: ComparisonSide[]
  choices: RevisionChoice[]
  finding?: { kind: 'changed' | 'unchanged'; values: [string, string] } | null
  verification_error?: 'output_limit' | null
}

const statusLabel = {
  complete: 'Comparison complete',
  partial: 'Partial comparison',
  insufficient_evidence: 'Insufficient evidence',
  clarification_required: 'Choose two revisions',
}

interface Props {
  comparison: RevisionComparison
  onOpenPassage: (side: ComparisonSide, claim: PassageClaim, trigger: HTMLButtonElement) => void
  onChoose: () => void
}

export default function ComparisonResult({ comparison, onOpenPassage, onChoose }: Props) {
  const { status, sides, finding, verification_error } = comparison
  const interrupted = verification_error === 'output_limit'

  return (
    <section className="comparison-result" aria-label="Revision comparison">
      <h2 className="comparison-status" data-status={status}>
        {interrupted && status === 'insufficient_evidence' ? 'Verification interrupted' : statusLabel[status]}
      </h2>
      {interrupted && <p className="comparison-gap">The model reached its output limit during verification.</p>}
      {status === 'clarification_required' ? (
        <button type="button" className="comparison-toggle" onClick={onChoose}>
          Open revision picker
        </button>
      ) : (
        <>
          {finding && <p className="comparison-finding">{finding.kind === 'changed' ? 'Value changed' : 'Equivalent values'}</p>}
          <div className="comparison-columns">
            {sides.map((side, index) => (
              <section className="comparison-side" key={side.revision_id}>
                <h3 translate="no">{side.source}</h3>
                <p className="comparison-revision" translate="no">Revision {side.revision_id.slice(0, 8)}</p>
                {finding && <p className="comparison-value">{finding.values[index]}</p>}
                {side.claims.length === 0 && <p className="comparison-gap">No supporting passage verified.</p>}
                {side.claims.map((claim, claimIndex) => (
                  <div className="comparison-claim" key={`${claim.passage_id}-${claimIndex}`}>
                    <blockquote>{claim.quote}</blockquote>
                    <button
                      className="source-badge-btn comparison-citation"
                      type="button"
                      aria-label={`Open passage ${claimIndex + 1} on page ${claim.page} of ${side.source}, revision ${side.revision_id.slice(0, 8)}`}
                      onClick={(event) => onOpenPassage(side, claim, event.currentTarget)}
                    >
                      <Eye size={14} aria-hidden="true" /> View passage · Page {claim.page}
                    </button>
                  </div>
                ))}
                {!!side.missing_facts?.length && (
                  <div className="comparison-gap">
                    <p>Still unverified</p>
                    <ul>{side.missing_facts.map((fact, index) => <li key={index}>{fact}</li>)}</ul>
                  </div>
                )}
              </section>
            ))}
          </div>
        </>
      )}
    </section>
  )
}
