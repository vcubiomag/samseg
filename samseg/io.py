from operator import itemgetter
from collections import namedtuple


GMMparameter = namedtuple('GMMparameter', 'mergedName numberOfComponents searchStrings')


def kvlReadSharedGMMParameters(fileName):
    # Read text file where each line is formatted as:
    #   mergedName numberOfComponents searchString(s)
    sharedGMMParameters = []
    with open(fileName) as fid:
        for textLine in fid:
            components = textLine.split()
            if len(components) > 0 and components[0] != '#':
                if len(components) < 2:
                    raise ValueError(f"Can't parse line: {textLine}")
                mergedName = components[0]
                numberOfComponents = int(components[1])
                searchStrings = components[2:]
                sharedGMMParameters.append(GMMparameter(mergedName, numberOfComponents, searchStrings))
    return sharedGMMParameters


def kvlReadCompressionLookupTable(fileName):
    # Format is "FreeSurferLabel compressedLabel name R G B A"
    table = []
    with open(fileName) as fid:
        for line in fid:
            FreeSurferLabel, compressedLabel, name, R, G, B, A = [
                data_type(value) for data_type, value in zip(
                    (int, int, str, int, int, int, int),
                    line.split())]
            table.append({
                'FreeSurferLabel': FreeSurferLabel,
                'compressedLabel': compressedLabel,
                'name': name,
                'color': [R, G, B, A],
            })
    # Sort output according to compressedLabel
    table = sorted(table, key=itemgetter('compressedLabel'))
    FreeSurferLabels, names, colors = [[entry[key] for entry in table] for key in ['FreeSurferLabel', 'name', 'color']]
    return FreeSurferLabels, names, colors
