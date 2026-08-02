def pad_sequences(sequences, maxlen=1225):
    padded = []
    for sequence in sequences:
        if len(sequence) >= maxlen:
            padded.append(list(sequence[:maxlen]))
        else:
            padded.append(list(sequence) + [0] * (maxlen - len(sequence)))
    return padded
