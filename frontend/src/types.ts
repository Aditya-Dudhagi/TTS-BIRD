export type Column = {
  name: string
  data_type: string
  is_primary_key: boolean
  is_foreign_key: boolean
  foreign_key_to?: string
  description?: string
}

export type Table = {
  name: string
  description?: string
  columns: Column[]
}

export type SchemaResponse = {
  database: string
  description: string
  table_count: number
  tables: Table[]
  relationships: Array<{
    from_table: string
    from_column: string
    to_table: string
    to_column: string
  }>
}

export type QueryResponse = {
  query_id: string
  question: string
  generated_sql?: string
  execution_status?: 'SUCCESS' | 'FAILED' | 'NOT_EXECUTED'
  execution_error?: string | null
  query_results?: {
    column_names: string[]
    rows: any[][]
    row_count: number
  } | null
  selected_tables: string[]
  bridge_tables: string[]
  retrieval_results: Record<string, any>
  rrf_results: Record<string, any>
  graph_expanded_tables: string[]
  retained_columns: Record<string, any>
  cross_encoder_scores: Record<string, number>
  confidence_scores: Record<string, number>
  confidence_margin: number
  confidence_threshold: number
  subgraph_variance: number
  routing_decision: string
  routing_reason: string
  primary_subgraph?: any
  runner_up_subgraph?: any
  clusters: any[]
  execution_metadata: Record<string, number | any>
  deco_search: {
    generated_sql?: string
    branch_used?: string
    judger_result?: any
    execution_result?: {
      success: boolean
      executed_sql?: string | null
      rows: any[]
      column_names: string[]
      row_count: number
      error_message?: string
      execution_time_ms: number
    }
    escalation_reason?: string
    unavailable_reason?: string
  }
  groq_configured: boolean
}
