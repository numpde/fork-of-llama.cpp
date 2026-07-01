// Chat conversion functions for server (Responses API, Anthropic API, OAI streaming diffs)

#pragma once

#include "chat.h"
#include "server-http.h"

#include <nlohmann/json_fwd.hpp>

#include <map>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

// Internal metadata carried after Responses-to-Chat conversion; it is not part of either public API.
inline constexpr const char * SERVER_CHAT_RESPONSES_CUSTOM_TOOL_NAMES = "__llama_responses_custom_tool_names";

bool server_chat_responses_is_custom_tool_name(
        const std::vector<std::string> & custom_tool_names,
        const std::string & name);

json server_chat_responses_tool_call_output_item(
        const common_chat_tool_call & tool_call,
        const std::vector<std::string> & custom_tool_names,
        bool in_progress);

// Convert OpenAI Responses API format to OpenAI Chat Completions API format
json server_chat_convert_responses_to_chatcmpl(const json & body);

// Convert Anthropic Messages API format to OpenAI Chat Completions API format
json server_chat_convert_anthropic_to_oai(const json & body);

// convert OpenAI transcriptions API format to OpenAI Chat Completions API format
json convert_transcriptions_to_chatcmpl(
    const json & body,
    const common_chat_templates * tmpls,
    const std::map<std::string, uploaded_file> & in_files,
    std::vector<raw_buffer> & out_files);

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff);
