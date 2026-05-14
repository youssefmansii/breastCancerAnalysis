import { createClient } from "@supabase/supabase-js";

const supabaseUrl = import.meta.env.VITE_SUPABASE_URL;
const supabaseAnonKey = import.meta.env.VITE_SUPABASE_ANON_KEY;

export const isSupabaseConfigured = Boolean(supabaseUrl && supabaseAnonKey);

export const supabase = isSupabaseConfigured
  ? createClient(supabaseUrl, supabaseAnonKey)
  : null;

export async function savePatientCase(payload) {
  if (!supabase) {
    return { data: null, error: new Error("Supabase is not configured.") };
  }

  return supabase.from("patient_cases").insert(payload).select().single();
}

export async function fetchPatientCases() {
  if (!supabase) {
    return { data: [], error: null };
  }

  return supabase
    .from("patient_cases")
    .select("*")
    .order("created_at", { ascending: false })
    .limit(20);
}
