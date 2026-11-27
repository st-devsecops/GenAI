{{- define "resolveai.labels" -}}
app.kubernetes.io/part-of: resolveai
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end }}

{{- define "resolveai.ollamaUrl" -}}
{{- if .Values.ollama.enabled }}http://ollama:11434{{- else }}http://host.minikube.internal:11434{{- end }}
{{- end }}
